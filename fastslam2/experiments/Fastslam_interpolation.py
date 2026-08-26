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

# ##############################################################################
# Part 1: 核心类定义 (ParticleFilter 和 Particle)
# ##############################################################################

class ParticleFilter:
    def __init__(self, numParticles, ogParameters, smParameters):
        self.numParticles = numParticles
        # Store parameters to be passed to each particle
        self.ogParameters = ogParameters
        self.smParameters = smParameters
        self.particles = []
        # The ParticleFilter itself no longer holds a global map or scan matcher
        self.initParticles()

    def initParticles(self):
        for i in range(self.numParticles):
            # Each particle is created with the necessary parameters for its own map/matcher
            p = Particle(self.ogParameters, self.smParameters)
            self.particles.append(p)

    def updateParticles(self, reading, count, timestamp):
        for p in self.particles:
            # The particle updates itself using its own internal state and map
            p.update(reading, count, timestamp)

    def weightUnbalanced(self):
        self.normalizeWeights()
        weights = np.array([p.weight for p in self.particles])
        # Prevent division by zero if all weights are zero
        if np.sum(np.square(weights)) == 0:
            return True # Highly unstable, force resampling
        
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
            # If all particles have zero weight, re-initialize to uniform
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
        # Each particle gets its own map (og) and scan matcher (sm)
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
        self.updateTrajectory(matchedReading, timestamp)
        self.prevMatchedReading, self.prevRawReading = matchedReading, reading
        self.weight *= confidence

    def updateTrajectory(self, matchedReading, timestamp):
        x, y, theta = matchedReading['x'], matchedReading['y'], matchedReading['theta']
        self.xTrajectory.append(x)
        self.yTrajectory.append(y)
        self.thetaTrajectory.append(theta)
        self.timestampTrajectory.append(timestamp)

# ##############################################################################
# Part 2: 新增的辅助函数 (插值与保存)
# ##############################################################################

def interpolate_pose(start_pose, end_pose, target_timestamp):
    """
    在两个位姿之间进行插值。
    位置使用线性插值(Lerp)，姿态使用球面线性插值(Slerp)。
    """
    start_time = start_pose['timestamp']
    end_time = end_pose['timestamp']
    
    if end_time <= start_time:
        return start_pose

    alpha = (target_timestamp - start_time) / (end_time - start_time)
    alpha = max(0.0, min(1.0, alpha))

    start_pos = np.array([start_pose['x'], start_pose['y'], start_pose['z']])
    end_pos = np.array([end_pose['x'], end_pose['y'], end_pose['z']])
    inter_pos = (1 - alpha) * start_pos + alpha * end_pos

    start_quat = np.array([start_pose['qx'], start_pose['qy'], start_pose['qz'], start_pose['qw']])
    end_quat = np.array([end_pose['qx'], end_pose['qy'], end_pose['qz'], end_pose['qw']])

    dot = np.dot(start_quat, end_quat)

    if dot < 0.0:
        end_quat = -end_quat
        dot = -dot
    
    dot = np.clip(dot, -1.0, 1.0)
    
    theta = np.arccos(dot) * alpha
    
    if np.abs(np.sin(theta)) < 1e-6:
        inter_quat = (1 - alpha) * start_quat + alpha * end_quat
    else:
        q_perp = end_quat - start_quat * dot
        q_perp = q_perp / np.linalg.norm(q_perp)
        inter_quat = np.cos(theta) * start_quat + np.sin(theta) * q_perp

    inter_quat = inter_quat / np.linalg.norm(inter_quat)

    interpolated_pose = {
        "timestamp": float(target_timestamp),
        "x": inter_pos[0], "y": inter_pos[1], "z": inter_pos[2],
        "qx": inter_quat[0], "qy": inter_quat[1], "qz": inter_quat[2], "qw": inter_quat[3]
    }
    
    return interpolated_pose

def save_all_poses_to_json(all_poses, output_path, filename):
    """
    将所有位姿一次性保存到JSON文件。
    """
    if not all_poses:
        print("Warning: Pose list is empty, nothing to save.")
        return

    output_directory = os.path.join(DATA_ROOT, RECORDING_NAME, output_path)
    if not os.path.exists(output_directory):
        os.makedirs(output_directory)

    full_filepath = os.path.join(output_directory, filename)

    all_poses.sort(key=lambda p: p['timestamp'])

    with open(full_filepath, 'w') as f:
        json.dump(all_poses, f, indent=4)

# ##############################################################################
# Part 3: 重写后的主处理流程
# ##############################################################################

def processSensorData(pf: ParticleFilter, sensorData, output_directory, output_filename, plotTrajectory=True, debugOgMap=False):
    fuser = LidarFuser()
    totalFrames = len(sensorData)
    
    keyframe_interval = 10
    all_poses = []
    prev_keyframe_pose = None
    last_index = totalFrames - 1

    for i, entry in enumerate(sensorData):
        count = i + 1
        
        if i % keyframe_interval == 0 or i == last_index:
            print(f"--- Processing Keyframe {count}/{totalFrames} ---")
            
            timestamp_val = entry['timestamp']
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
            
            best_particle = pf.get_best_particle()
            if not best_particle.xTrajectory:
                continue

            x = best_particle.xTrajectory[-1]
            y = best_particle.yTrajectory[-1]
            theta = best_particle.thetaTrajectory[-1]
            half_theta = theta / 2.0
            
            current_keyframe_pose = {
                "timestamp": float(timestamp_val),
                "x": x, "y": y, "z": 0.0,
                "qx": 0.0, "qy": 0.0,
                "qz": math.sin(half_theta), "qw": math.cos(half_theta)
            }

            if prev_keyframe_pose:
                start_interval_index = i - (i % keyframe_interval if i % keyframe_interval != 0 else keyframe_interval) + 1
                if i == last_index and i % keyframe_interval !=0:
                     start_interval_index = i - (i % keyframe_interval) + 1
                else:
                    start_interval_index = i - keyframe_interval + 1

                end_interval_index = i
                
                print(f"Interpolating frames from index {start_interval_index} to {end_interval_index - 1}...")
                
                for j in range(start_interval_index, end_interval_index):
                    intermediate_timestamp = sensorData[j]['timestamp']
                    interpolated_pose = interpolate_pose(prev_keyframe_pose, current_keyframe_pose, intermediate_timestamp)
                    all_poses.append(interpolated_pose)

            all_poses.append(current_keyframe_pose)
            
            prev_keyframe_pose = current_keyframe_pose
        
        else:
            print(f"Skipping frame {count}/{totalFrames}")

    save_all_poses_to_json(all_poses, output_directory, output_filename)
    
    print("--- Processing finished ---")
    return pf.get_best_particle()

# ##############################################################################
# Part 4: 主函数入口
# ##############################################################################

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
    
    sensorData = readJson(os.path.join(DATA_ROOT, RECORDING_NAME1, SAVEDFILE3, 'DualSensorData.json'))

    initXY = sensorData[0]['data']
    
    numParticles = 50
    
    ogParameters = [initMapXLength, initMapYLength, initXY, unitGridSize, lidarFOV, lidarMaxRange, numSamplesPerRev, wallThickness]
    smParameters = [scanMatchSearchRadius, scanMatchSearchHalfRad, scanSigmaInNumGrid, moveRSigma, maxMoveDeviation, turnSigma, missMatchProbAtCoarse, coarseFactor]
    
    pf = ParticleFilter(numParticles, ogParameters, smParameters)
    
    output_directory = os.path.join(DATA_ROOT, RECORDING_NAME1, SAVEDFILE3)
    # 建议为输出文件使用一个新名称，以区分结果
    output_filename = 'pose_slam_interpolated.json'
    
    processSensorData(
        pf, 
        sensorData, 
        output_directory=output_directory, 
        output_filename=output_filename,
        plotTrajectory=False)

if __name__ == '__main__':
    main()