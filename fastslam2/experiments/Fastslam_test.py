import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from OccupancyGrid import OccupancyGrid
from ScanMatcher_OGBased_test import ScanMatcher
from LidarFusion import LidarFuser
from config import RECORDING_NAME, DATA_ROOT,RECORDING_NAME1,SAVEDFILE3
import math
import copy
import os


class ParticleFilter:
    def __init__(self, numParticles, ogParameters, smParameters):
        self.numParticles = numParticles
        self.ogParameters = ogParameters
        self.smParameters = smParameters
        self.particles = []
        self.initParticles()

    def initParticles(self):
        for i in range(self.numParticles):
            # Each particle is created with the necessary parameters for its own map/matcher
            p = Particle(self.ogParameters, self.smParameters)
            self.particles.append(p)


    
    def updateParticles(self, reading, count, timestamp):
        for p in self.particles:
            p.update(reading, count, timestamp)

    def weightUnbalanced(self):
        self.normalizeWeights()
        weights = np.array([p.weight for p in self.particles])
        if np.sum(np.square(weights)) == 0:
            return True 
        
        n_eff = 1.0 / np.sum(np.square(weights))
        print(f"Effective particles (N_eff): {n_eff:.2f}/{self.numParticles}")
        
        # Resample if effective particle count is less than a threshold (e.g., half)
        if n_eff < self.numParticles / 2.0:
            return True
        else:
            return False

    def normalizeWeights(self):
        weightSum = sum(p.weight for p in self.particles)
        if weightSum == 0:
            for p in self.particles:
                p.weight = 1.0 / self.numParticles
        else:
            for p in self.particles:
                p.weight /= weightSum

    def resample(self):
        self.normalizeWeights()
        weights = np.array([p.weight for p in self.particles])
        
        old_particles = self.particles
        resampled_indices = np.random.choice(
            len(old_particles),
            size=self.numParticles,
            p=weights
        )

        self.particles = []
        for i in resampled_indices:
            # Use deepcopy to ensure each new particle has a unique copy of the map
            self.particles.append(copy.deepcopy(old_particles[i]))

        # Reset weights of the new particle set to be uniform
        for p in self.particles:
            p.weight = 1.0 / self.numParticles

    def get_best_particle(self):
        return max(self.particles, key=lambda p: p.weight)

class Particle:
    def __init__(self, ogParameters, smParameters):
        initMapXLength, initMapYLength, initXY, unitGridSize, lidarFOV, lidarMaxRange, numSamplesPerRev, wallThickness = ogParameters
        self.og = OccupancyGrid(initMapXLength, initMapYLength, initXY, unitGridSize, lidarFOV, numSamplesPerRev, lidarMaxRange, wallThickness)
        
        scanMatchSearchRadius, scanMatchSearchHalfRad, scanSigmaInNumGrid,  moveRSigma, maxMoveDeviation, turnSigma, missMatchProbAtCoarse, coarseFactor  = smParameters
        self.sm = ScanMatcher(self.og, scanMatchSearchRadius, scanMatchSearchHalfRad, scanSigmaInNumGrid, moveRSigma, maxMoveDeviation, turnSigma, missMatchProbAtCoarse, coarseFactor)

        self.xTrajectory = []
        self.yTrajectory = []
        self.thetaTrajectory = []
        self.timestampTrajectory = [] 
        self.weight = 1.0
        
        self.prevMatchedReading = None
        self.prevRawReading = None
        self.prevRawMovingTheta = None
        self.prevMatchedMovingTheta = None

    def updateEstimatedPose(self, currentRawReading):
        estimatedTheta = self.prevMatchedReading['theta'] + currentRawReading['theta'] - self.prevRawReading['theta']
        estimatedReading = {'x': self.prevMatchedReading['x'], 'y': self.prevMatchedReading['y'], 'theta': estimatedTheta,
                            'range': currentRawReading['range']}
        dx, dy = currentRawReading['x'] - self.prevRawReading['x'], currentRawReading['y'] - self.prevRawReading['y']
        estMovingDist = math.sqrt(dx ** 2 + dy ** 2)
        rawX, rawY, prevRawX, prevRawY = currentRawReading['x'], currentRawReading['y'], self.prevRawReading['x'], \
                                         self.prevRawReading['y']
        rawXMove, rawYMove = rawX - prevRawX, rawY - prevRawY
        rawMove = math.sqrt((rawX - prevRawX) ** 2 + (rawY - prevRawY) ** 2)

        if rawMove > 0.3:
            if self.prevRawMovingTheta is not None:
                rawMovingTheta = math.atan2(rawYMove, rawXMove)
                rawTurnTheta = rawMovingTheta - self.prevRawMovingTheta
                estMovingTheta = self.prevMatchedMovingTheta + rawTurnTheta
            else:
                rawMovingTheta = math.atan2(rawYMove, rawXMove)
                estMovingTheta = None
        else:
            rawMovingTheta = None
            estMovingTheta = None

        return estimatedReading, estMovingDist, estMovingTheta, rawMovingTheta

    def getMovingTheta(self, matchedReading):
        if not self.xTrajectory:
            return None
        x, y = matchedReading['x'], matchedReading['y']
        prevX, prevY = self.xTrajectory[-1], self.yTrajectory[-1]
        xMove, yMove = x - prevX, y - prevY
        move = math.sqrt(xMove ** 2 + yMove ** 2)
        if move > 1e-6: # Avoid division by zero
            return math.atan2(yMove, xMove)
        else:
            return self.thetaTrajectory[-1] # If no movement, assume previous orientation

    
    def update(self, reading, count, timestamp):
        if not self.xTrajectory: # First frame
            self.prevRawMovingTheta, self.prevMatchedMovingTheta = None, None
            matchedReading, confidence = reading, 1.0
        else:
            currentRawReading = reading
            estimatedReading, estMovingDist, estMovingTheta, rawMovingTheta = self.updateEstimatedPose(currentRawReading)
            # Use the particle's own scan matcher
            matchedReading, confidence = self.sm.matchScan(estimatedReading, estMovingDist, estMovingTheta, count, matchMax=False)
            self.prevRawMovingTheta = rawMovingTheta
            self.prevMatchedMovingTheta = self.getMovingTheta(matchedReading)
        
        # Update the particle's own map with the newly matched reading
        self.og.updateOccupancyGrid(matchedReading)

        # Pass timestamp to updateTrajectory
        self.updateTrajectory(matchedReading, timestamp)
        self.prevMatchedReading, self.prevRawReading = matchedReading, reading
        self.weight *= confidence

  
    def updateTrajectory(self, matchedReading, timestamp):
        x, y, theta = matchedReading['x'], matchedReading['y'], matchedReading['theta']
        self.xTrajectory.append(x)
        self.yTrajectory.append(y)
        self.thetaTrajectory.append(theta)
        self.timestampTrajectory.append(timestamp)


def processSensorData(pf: ParticleFilter, sensorData,output_directory,output_filename, plotTrajectory=True, debugOgMap = False):
    fuser = LidarFuser()
    timestamps = []
    totalFrames = len(sensorData)
    
    for i, entry in enumerate(sensorData):
        count = i + 1
        print(f"{count}/{totalFrames} ")
        
        timestamp_val = entry['timestamp']
        timestamps.append(timestamp_val)
        
        scan_data = entry['data']
        fused_ranges = fuser.process_scan(scan_data['front_range'], scan_data['rear_range'])
        fused_reading = {
            'x': scan_data['x'], 'y': scan_data['y'],
            'theta': scan_data['theta'], 'range': fused_ranges
        }

        pf.updateParticles(fused_reading, count, timestamp_val)
        
        if pf.weightUnbalanced():
            pf.resample()
            print("Resampling executed")
        
        generate_pose_json(
            pf.get_best_particle(), 
            output_path=output_directory,
            filename=output_filename
        )
    
    best_particle = pf.get_best_particle()
    
    # You can add plotting of the final best particle's map here if desired
    # best_particle.og.plotOccupancyGrid()
    
    return best_particle, timestamps



def generate_pose_json(best_particle, output_path, filename):
    if not best_particle or not best_particle.xTrajectory:
        print("Warning: Trajectory is empty, cannot save pose.")
        return

    output_directory = os.path.join(DATA_ROOT, RECORDING_NAME, output_path)
    if not os.path.exists(output_directory):
        os.makedirs(output_directory)

    full_filepath = os.path.join(output_directory, filename)

    
    poses = []
    for i in range(len(best_particle.xTrajectory)):
        
        timestamp = best_particle.timestampTrajectory[i]
        x = best_particle.xTrajectory[i]
        y = best_particle.yTrajectory[i]
        theta = best_particle.thetaTrajectory[i]
        half_theta = theta / 2.0
        
        pose_entry = {
            "timestamp": float(timestamp), 
            "x": x, 
            "y": y, 
            "z": 0.0,
            "qx": 0.0,
            "qy": 0.0,
            "qz": math.sin(half_theta), 
            "qw": math.cos(half_theta)
        }
        poses.append(pose_entry)

    with open(full_filepath, 'w') as f:
        json.dump(poses, f, indent=4)


def readJson(jsonFile):
    with open(jsonFile, 'r') as f:
        input_data = json.load(f)
    sensor_data_list = input_data['map']
    return sorted(sensor_data_list, key=lambda e: e['timestamp'])

def main():
    fuser_for_params = LidarFuser()
    
    initMapXLength, initMapYLength, unitGridSize, lidarMaxRange = 60, 60, 0.03, 10
    lidarFOV = 2 * np.pi  
    numSamplesPerRev = fuser_for_params.num_angular_bins 

    scanMatchSearchRadius = 3.0
    scanMatchSearchHalfRad = 0.25 
    scanSigmaInNumGrid = 2.5
    wallThickness = 5 * unitGridSize
    moveRSigma = 0.15
    maxMoveDeviation = 0.4
    turnSigma = 0.4
    missMatchProbAtCoarse = 0.15
    coarseFactor = 5
    
    sensorData = readJson(os.path.join(DATA_ROOT, RECORDING_NAME1,SAVEDFILE3,'DualSensorData.json'))

    initXY = sensorData[0]['data']
    
    numParticles = 50
    
    ogParameters = [initMapXLength, initMapYLength, initXY, unitGridSize, lidarFOV, lidarMaxRange, numSamplesPerRev, wallThickness]
    smParameters = [scanMatchSearchRadius, scanMatchSearchHalfRad, scanSigmaInNumGrid, moveRSigma, maxMoveDeviation, turnSigma, missMatchProbAtCoarse, coarseFactor]
    
    pf = ParticleFilter(numParticles, ogParameters, smParameters)
    
    output_directory = os.path.join(DATA_ROOT, RECORDING_NAME1,SAVEDFILE3)
    output_filename = 'pose_slam_optimized.json'
    processSensorData(
        pf, 
        sensorData, 
        output_directory=output_directory, 
        output_filename=output_filename,
        plotTrajectory=False)

if __name__ == '__main__':
    main()