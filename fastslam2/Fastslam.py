import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from OccupancyGrid import OccupancyGrid
from ScanMatcher_OGBased import ScanMatcher
from LidarFusion import LidarFuser
from config import RECORDING_NAME, DATA_ROOT,RECORDING_NAME1,SAVEDFILE9
import math
import copy
import os


class ParticleFilter:
    def __init__(self, numParticles, ogParameters, smParameters):
        self.numParticles = numParticles
        self.particles = []
        initMapXLength, initMapYLength, initXY, unitGridSize, lidarFOV, lidarMaxRange, numSamplesPerRev, wallThickness = ogParameters
        self.og = OccupancyGrid(initMapXLength, initMapYLength, initXY, unitGridSize, lidarFOV, numSamplesPerRev, lidarMaxRange, wallThickness)
        
        scanMatchSearchRadius, scanMatchSearchHalfRad, scanSigmaInNumGrid,  moveRSigma, maxMoveDeviation,\
        turnSigma, missMatchProbAtCoarse, coarseFactor  = smParameters
        self.sm = ScanMatcher(self.og, scanMatchSearchRadius, scanMatchSearchHalfRad, scanSigmaInNumGrid, moveRSigma, maxMoveDeviation, turnSigma, missMatchProbAtCoarse, coarseFactor)

        self.initParticles()

    def initParticles(self):
        for i in range(self.numParticles):
            p = Particle()
            self.particles.append(p)


    def updateParticles(self, reading, count):
        for p in self.particles:
            p.update(reading, count, self.sm)

    def weightUnbalanced(self):
        self.normalizeWeights()
        variance = 0
        for p in self.particles:
            variance += (p.weight - 1 / self.numParticles) ** 2
        print(f"Weight variance: {variance}") 
        weights = np.array([p.weight for p in self.particles])
        n_eff = 1.0 / np.sum(np.square(weights))
        print(f"Effective particles (N_eff): {n_eff:.2f}/{self.numParticles}")
        if n_eff < self.numParticles / 2.0: # 当有效粒子数小于总数的一半时
            return True # 需要resample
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
        weights = np.array([p.weight for p in self.particles])
        

        if not np.isclose(np.sum(weights), 1.0):
             weights = weights / np.sum(weights)

        old_particles = self.particles
        resampled_indices = np.random.choice(
            len(self.particles),
            size=self.numParticles,
            p=weights
        )

        self.particles = []
        for i in resampled_indices:
            self.particles.append(copy.deepcopy(old_particles[i]))

        for p in self.particles:
            p.weight = 1.0 / self.numParticles

    def get_best_particle(self):
        return max(self.particles, key=lambda p: p.weight)

class Particle:
    def __init__(self):
        self.xTrajectory = []
        self.yTrajectory = []
        self.thetaTrajectory = []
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
                if rawYMove > 0:
                    rawMovingTheta = math.acos(rawXMove / rawMove)
                else:
                    rawMovingTheta = -math.acos(rawXMove / rawMove)
                rawTurnTheta = rawMovingTheta - self.prevRawMovingTheta
                estMovingTheta = self.prevMatchedMovingTheta + rawTurnTheta
            else:
                if rawYMove > 0:
                    rawMovingTheta = math.acos(rawXMove / rawMove)
                else:
                    rawMovingTheta = -math.acos(rawXMove / rawMove)
                estMovingTheta = None
        else:
            rawMovingTheta = None
            estMovingTheta = None

        return estimatedReading, estMovingDist, estMovingTheta, rawMovingTheta

    def getMovingTheta(self, matchedReading):
        if not self.xTrajectory: # 如果轨迹为空
            return None
        x, y = matchedReading['x'], matchedReading['y']
        prevX, prevY = self.xTrajectory[-1], self.yTrajectory[-1]
        xMove, yMove = x - prevX, y - prevY
        move = math.sqrt(xMove ** 2 + yMove ** 2)
        if move != 0:
            if yMove > 0:
                movingTheta = math.acos(xMove / move)
            else:
                movingTheta = -math.acos(xMove / move)
        else:
            movingTheta = None
        return movingTheta

    def update(self, reading, count, sm: ScanMatcher):
        if not self.xTrajectory: # 判断是否为第一帧
            self.prevRawMovingTheta, self.prevMatchedMovingTheta = None, None
            matchedReading, confidence = reading, 1.0
        else:
            currentRawReading = reading
            estimatedReading, estMovingDist, estMovingTheta, rawMovingTheta = self.updateEstimatedPose(currentRawReading)
            matchedReading, confidence = sm.matchScan(estimatedReading, estMovingDist, estMovingTheta, count, matchMax=False)
            self.prevRawMovingTheta = rawMovingTheta
            self.prevMatchedMovingTheta = self.getMovingTheta(matchedReading)
        
        self.updateTrajectory(matchedReading)
    
        self.prevMatchedReading, self.prevRawReading = matchedReading, reading
        self.weight *= confidence

    def updateTrajectory(self, matchedReading):
        x, y, theta = matchedReading['x'], matchedReading['y'], matchedReading['theta']
        self.xTrajectory.append(x)
        self.yTrajectory.append(y)
        self.thetaTrajectory.append(theta)



def processSensorData(pf: ParticleFilter, sensorData,output_directory,output_filename, plotTrajectory=True, debugOgMap = False):
    fuser = LidarFuser()
    timestamps = []
    totalFrames = len(sensorData)
    last_index = totalFrames - 1
    
    for i, entry in enumerate(sensorData):
        
        # if i % 10 != 0 and i != last_index:
        #     continue 
        
        count = i + 1
        print(f"{count}/{totalFrames} ")
        
        timestamp_val = entry['timestamp']
        timestamps.append(timestamp_val)
        
        scan_data = entry['data']
        raw_front_ranges = scan_data['front_range']
        raw_rear_ranges  = scan_data['rear_range']
        fused_ranges     = fuser.process_scan(raw_front_ranges, raw_rear_ranges)
        fused_reading    = {
            'x': scan_data['x'],
            'y': scan_data['y'],
            'theta': scan_data['theta'],
            'range': fused_ranges
        }

        pf.updateParticles(fused_reading, count)

        best_particle_this_step = pf.get_best_particle()
        if best_particle_this_step.prevMatchedReading:
            pf.og.updateOccupancyGrid(best_particle_this_step.prevMatchedReading)
        
        if pf.weightUnbalanced():
            pf.resample()
            print("Resampling executed")
        
        generate_pose_json(
            best_particle_this_step,
            timestamp_val,
            output_path=output_directory,
            filename=output_filename
        )
        
    
    
    best_particle = pf.get_best_particle()

    # if plotTrajectory and best_particle:
    #     # ... (最终绘图逻辑保持不变)
    #     plt.figure(figsize=(12, 12))
    #     plt.plot(best_particle.xTrajectory, best_particle.yTrajectory,
    #              'b-', label='Best Particle Trajectory')
    #     # ...
    #     plt.show()

    return best_particle, timestamps


def generate_pose_json(best_particle, current_timestamp, output_path, filename):
    if not best_particle or not best_particle.xTrajectory:
        print("Warning: Trajectory is empty, cannot save pose.")
        return

    output_directory = os.path.join(DATA_ROOT, RECORDING_NAME, output_path)
    if not os.path.exists(output_directory):
        os.makedirs(output_directory)

    full_filepath = os.path.join(output_directory, filename)

    poses = []
    if os.path.exists(full_filepath):
        try:
            with open(full_filepath, 'r') as f:
                poses = json.load(f)
            if not isinstance(poses, list):
                print(f"Warning: {filename} is not a list. Starting fresh.")
                poses = []
        except json.JSONDecodeError:
            print(f"Warning: Could not decode JSON from {filename}. Starting fresh.")
            poses = []
    
    x = best_particle.xTrajectory[-1]
    y = best_particle.yTrajectory[-1]
    theta = best_particle.thetaTrajectory[-1]
    
    half_theta = theta / 2.0
    #print(f"DEBUG: current_timestamp is {current_timestamp}, type is {type(current_timestamp)}")
    if isinstance(current_timestamp, list):
        timestamp_to_save = current_timestamp[-1]
    else:
        timestamp_to_save = current_timestamp
    pose_entry = {
        "timestamp": float(timestamp_to_save),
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

    scanMatchSearchRadius, scanMatchSearchHalfRad, scanSigmaInNumGrid, wallThickness, moveRSigma, maxMoveDeviation, turnSigma, \
        missMatchProbAtCoarse, coarseFactor = 2.5, 0.25, 2, 5 * unitGridSize, 0.1, 0.25, 0.3, 0.15, 5
    
    
    sensorData = readJson(os.path.join(DATA_ROOT, RECORDING_NAME1,SAVEDFILE9,'DualSensorData.json'))

    initXY = sensorData[0]['data']
    numParticles = 50
    
    ogParameters = [initMapXLength, initMapYLength, initXY, unitGridSize, lidarFOV, lidarMaxRange, numSamplesPerRev, wallThickness]
    smParameters = [scanMatchSearchRadius, scanMatchSearchHalfRad, scanSigmaInNumGrid, moveRSigma, maxMoveDeviation, turnSigma, \
        missMatchProbAtCoarse, coarseFactor]
    
    pf = ParticleFilter(numParticles, ogParameters, smParameters)

    # best_particle, timestamps = processSensorData(pf, sensorData, output_filename,plotTrajectory=True)
    
    output_directory = os.path.join(DATA_ROOT, RECORDING_NAME1,SAVEDFILE9)
    output_filename = 'pose_slam.json'
    processSensorData(
        pf, 
        sensorData, 
        output_directory=output_directory, 
        output_filename=output_filename,
        plotTrajectory=False)
    #generate_pose_json(best_particle, timestamps, output_path=output_directory, filename="pose_30.json")

if __name__ == '__main__':
    
    main()