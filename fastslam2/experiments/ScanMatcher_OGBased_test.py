import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from OccupancyGrid import OccupancyGrid
from scipy.ndimage import gaussian_filter
import math

class ScanMatcher:
    def __init__(self, og, searchRadius, searchHalfRad, scanSigmaInNumGrid, moveRSigma, maxMoveDeviation, turnSigma, missMatchProbAtCoarse, coarseFactor):
        self.searchRadius = searchRadius
        self.searchHalfRad = searchHalfRad
        self.og = og
        self.scanSigmaInNumGrid = scanSigmaInNumGrid
        self.coarseFactor = coarseFactor
        self.moveRSigma = moveRSigma
        self.turnSigma = turnSigma
        self.missMatchProbAtCoarse = missMatchProbAtCoarse
        self.maxMoveDeviation = maxMoveDeviation

    def frameSearchSpace(self, estimatedX, estimatedY, unitLength, sigma, missMatchProbAtCoarse):
        maxScanRadius = 1.1 * self.og.lidarMaxRange + self.searchRadius
        xRangeList = [estimatedX - maxScanRadius, estimatedX + maxScanRadius]
        yRangeList = [estimatedY - maxScanRadius, estimatedY + maxScanRadius]
        
        self.og.checkAndExapndOG(xRangeList, yRangeList)
        xRangeListIdx, yRangeListIdx = self.og.convertRealXYToMapIdx(xRangeList, yRangeList)
        
        # Ensure indices are within bounds after potential expansion
        y_max, x_max = self.og.occupancyGridVisited.shape
        xRangeListIdx = np.clip(xRangeListIdx, 0, x_max-1)
        yRangeListIdx = np.clip(yRangeListIdx, 0, y_max-1)

        # Create a view for the search space from the particle's map
        og_visited_view = self.og.occupancyGridVisited[yRangeListIdx[0]:yRangeListIdx[1], xRangeListIdx[0]:xRangeListIdx[1]]
        og_total_view = self.og.occupancyGridTotal[yRangeListIdx[0]:yRangeListIdx[1], xRangeListIdx[0]:xRangeListIdx[1]]
        
        # Avoid division by zero
        ogMap = np.divide(og_visited_view, og_total_view, out=np.zeros_like(og_visited_view, dtype=float), where=og_total_view!=0)
        
        # Define obstacles based on probability
        ogMap = ogMap > 0.5 
        
        # Create the search space with a penalty for unknown areas
        idxEndX = int((xRangeList[1] - xRangeList[0]) / unitLength)
        idxEndY = int((yRangeList[1] - yRangeList[0]) / unitLength)
        searchSpace = math.log(missMatchProbAtCoarse) * np.ones((idxEndY + 1, idxEndX + 1))

        ogX_view = self.og.OccupancyGridX[yRangeListIdx[0]:yRangeListIdx[1], xRangeListIdx[0]:xRangeListIdx[1]]
        ogY_view = self.og.OccupancyGridY[yRangeListIdx[0]:yRangeListIdx[1], xRangeListIdx[0]:xRangeListIdx[1]]

        ogX, ogY = ogX_view[ogMap], ogY_view[ogMap]
        if ogX.size > 0:
            ogIdx = self.convertXYToSearchSpaceIdx(ogX, ogY, xRangeList[0], yRangeList[0], unitLength)
            # Set probability of occupied cells to 0 (log-prob) before blurring
            searchSpace[ogIdx[1], ogIdx[0]] = 0
            
        probSP = self.generateProbSearchSpace(searchSpace, sigma)
        return xRangeList, yRangeList, probSP

    def generateProbSearchSpace(self, searchSpace, sigma):
        probSP = gaussian_filter(searchSpace, sigma=sigma)
        probMin = probSP.min()
        # Keep the log-probabilities, don't clip them to 0
        # probSP[probSP > 0.5 * probMin] = 0 # This clipping can be too aggressive
        return probSP

    def matchScan(self, reading, estMovingDist, estMovingTheta, count, matchMax = True):
        """Iteratively find the best dx, dy and dtheta"""
        estimatedX, estimatedY, estimatedTheta, rMeasure = reading['x'], reading['y'], reading['theta'], reading['range']
        rMeasure = np.asarray(rMeasure)
        
        if count == 1:
            return reading, 1.0

        # Coarse Search
        coarseSearchStep = self.coarseFactor * self.og.unitGridSize
        coarseSigma = self.scanSigmaInNumGrid / self.coarseFactor
        xRangeList, yRangeList, probSP = self.frameSearchSpace(estimatedX, estimatedY, coarseSearchStep, coarseSigma, self.missMatchProbAtCoarse)
        _, _, matchedReading, _, coarseConfidence = self.searchToMatch(probSP, estimatedX, estimatedY,
            estimatedTheta, rMeasure, xRangeList, yRangeList, self.searchRadius,
                self.searchHalfRad, coarseSearchStep, estMovingDist, estMovingTheta,fineSearch=False, matchMax=matchMax)

        # Fine Search
        fineSearchStep = self.og.unitGridSize
        fineSigma = self.scanSigmaInNumGrid
        fineSearchHalfRad = self.searchHalfRad / self.coarseFactor # Smaller search radius for fine tuning
        fineMissMatchProbAtFine = self.missMatchProbAtCoarse ** (1.0 / self.coarseFactor) # Less penalty in fine search
        xRangeList, yRangeList, probSP = self.frameSearchSpace(matchedReading['x'], matchedReading['y'], fineSearchStep, fineSigma, fineMissMatchProbAtFine)
        matchedPx, matchedPy, matchedReading, convTotal, fineConfidence = self.searchToMatch(probSP, matchedReading['x'],
            matchedReading['y'], matchedReading['theta'], matchedReading['range'], xRangeList, yRangeList,
                coarseSearchStep, fineSearchHalfRad, fineSearchStep, estMovingDist, estMovingTheta, fineSearch=True, matchMax=True)

        # Return the confidence from the more decisive fine search
        return matchedReading, fineConfidence


    def covertMeasureToXY(self, estimatedX, estimatedY, estimatedTheta, rMeasure):
        num_points = len(rMeasure)
        final_angles = np.linspace(0, 2 * np.pi, num_points, endpoint=False)
        valid_indices = np.where(rMeasure < self.og.lidarMaxRange)[0]
        
        final_valid_ranges = rMeasure[valid_indices]
        final_valid_angles = final_angles[valid_indices]

        xs_base = final_valid_ranges * np.cos(final_valid_angles)
        ys_base = final_valid_ranges * np.sin(final_valid_angles)

        c, s = np.cos(estimatedTheta), np.sin(estimatedTheta)
        global_x = estimatedX + c * xs_base - s * ys_base
        global_y = estimatedY + s * xs_base + c * ys_base

        return global_x, global_y

    def searchToMatch(self, probSP, estimatedX, estimatedY, estimatedTheta, rMeasure, xRangeList, yRangeList,
                      searchRadius, searchHalfRad, unitLength, estMovingDist,  estMovingTheta, fineSearch = False, matchMax = True):
        px, py = self.covertMeasureToXY(estimatedX, estimatedY, estimatedTheta, rMeasure)
        numCellOfSearchRadius = int(searchRadius / unitLength)
        xMovingRange = np.arange(-numCellOfSearchRadius, numCellOfSearchRadius + 1)
        yMovingRange = np.arange(-numCellOfSearchRadius, numCellOfSearchRadius + 1)
        xv, yv = np.meshgrid(xMovingRange, yMovingRange)
        
        # Motion model likelihood
        dist_moved = np.sqrt((xv * unitLength) ** 2 + (yv * unitLength) ** 2)
        dist_diff = np.abs(dist_moved - estMovingDist)
        
        # Log-likelihood of motion model
        rv = -0.5 * np.square(dist_diff / self.moveRSigma)
        rv[dist_diff > self.maxMoveDeviation] = -np.inf  # Penalize heavily if deviation is too large

        if estMovingTheta is not None and not fineSearch:
            move_angle = np.arctan2(yv, xv)
            angle_diff = move_angle - estMovingTheta
            # Normalize angle difference
            angle_diff = (angle_diff + np.pi) % (2 * np.pi) - np.pi
            thetaWeight = -0.5 * np.square(angle_diff / self.turnSigma)
        else:
            thetaWeight = np.zeros(xv.shape)

        xv = xv.reshape((xv.shape[0], xv.shape[1], 1))
        yv = yv.reshape((yv.shape[0], yv.shape[1], 1))
        thetaRange = np.arange(-searchHalfRad, searchHalfRad + self.og.angularStep, self.og.angularStep)
        convTotal = np.zeros((len(thetaRange), xv.shape[0], xv.shape[1]))
        
        if px.size == 0: # No valid points in scan
             return estimatedX, estimatedY, {"x": estimatedX, "y": estimatedY, "theta": estimatedTheta, "range": rMeasure}, 0, 1e-10

        for i, theta in enumerate(thetaRange):
            rotatedPx, rotatedPy = self.rotate((estimatedX, estimatedY), (px, py), theta)
            rotatedPxIdx, rotatedPyIdx = self.convertXYToSearchSpaceIdx(rotatedPx, rotatedPy, xRangeList[0],
                                                                        yRangeList[0], unitLength)
            uniqueRotatedPxPyIdx = np.unique(np.column_stack((rotatedPxIdx, rotatedPyIdx)), axis=0)
            rotatedPxIdx, rotatedPyIdx = uniqueRotatedPxPyIdx[:, 0], uniqueRotatedPxPyIdx[:, 1]
            
            rotatedPxIdx = rotatedPxIdx.reshape(1, 1, -1) + xv
            rotatedPyIdx = rotatedPyIdx.reshape(1, 1, -1) + yv

            max_y, max_x = probSP.shape
            rotatedPxIdx = np.clip(rotatedPxIdx, 0, max_x - 1)
            rotatedPyIdx = np.clip(rotatedPyIdx, 0, max_y - 1)
            
            convResult = probSP[rotatedPyIdx, rotatedPxIdx]
            convResultSum = np.sum(convResult, axis=2)
            convResultSum += rv + thetaWeight
            convTotal[i, :, :] = convResultSum
        
        # Convert log-likelihood to likelihood for sampling/max
        convTotal_exp = np.exp(convTotal - np.max(convTotal)) # Normalize for stability

        if matchMax:
            maxIdx = np.unravel_index(np.argmax(convTotal_exp), convTotal.shape)
        else:
            prob_flat = convTotal_exp.flatten()
            prob_flat /= np.sum(prob_flat) # Normalize to a probability distribution
            if np.isnan(prob_flat).any(): # Handle case of all -inf
                maxIdx = (0,0,0)
            else:
                choice = np.random.choice(len(prob_flat), p=prob_flat)
                maxIdx = np.unravel_index(choice, convTotal.shape)

        confidence = np.sum(convTotal_exp)
        
        dx, dy, dtheta = xMovingRange[maxIdx[2]] * unitLength, yMovingRange[maxIdx[1]] * unitLength, thetaRange[maxIdx[0]]
        matchedReading = {"x": estimatedX + dx, "y": estimatedY + dy, "theta": estimatedTheta + dtheta,
                          "range": rMeasure}
        matchedPx, matchedPy = self.rotate((estimatedX, estimatedY), (px, py), dtheta)

        return matchedPx + dx, matchedPy + dy, matchedReading, convTotal, confidence

    def rotate(self, origin, point, angle):
        ox, oy = origin
        px, py = point
        c, s = np.cos(angle), np.sin(angle)
        qx = ox + c * (px - ox) - s * (py - oy)
        qy = oy + s * (px - ox) + c * (py - oy)
        return qx, qy

    def convertXYToSearchSpaceIdx(self, px, py, beginX, beginY, unitLength):
        xIdx = np.round((px - beginX) / unitLength).astype(int)
        yIdx = np.round((py - beginY) / unitLength).astype(int)
        return xIdx, yIdx

# ... (The main and other helper functions in this file are for standalone testing and remain unchanged) ...
def updateEstimatedPose(currentRawReading, prevMatchedReading, prevRawReading, prevRawMovingTheta, prevMatchedMovingTheta):
    estimatedTheta = prevMatchedReading['theta'] + currentRawReading['theta'] - prevRawReading['theta']#prerawreading是前一帧直接从sensordata里读出来的数据
    estimatedReading = {'x': prevMatchedReading['x'], 'y': prevMatchedReading['y'], 'theta': estimatedTheta, 'range': currentRawReading['range']}#currentrawreading是当前帧从sensordata里读出来的数据
    dx, dy = currentRawReading['x'] - prevRawReading['x'], currentRawReading['y'] - prevRawReading['y']
    estMovingDist = math.sqrt(dx**2 + dy**2)
    rawX, rawY, prevRawX, prevRawY = currentRawReading['x'], currentRawReading['y'], prevRawReading['x'], prevRawReading['y']
    rawXMove, rawYMove = rawX - prevRawX, rawY - prevRawY
    rawMove = math.sqrt((rawX - prevRawX) ** 2 + (rawY - prevRawY) ** 2)

    if rawMove > 0.3:
        if prevRawMovingTheta != None:#前一帧的movingtheta 在count==1时为0
            if rawYMove > 0:
                rawMovingTheta = math.acos(rawXMove / rawMove)  # between -pi and +pi 上方为正 下方为负
            else:
                rawMovingTheta = -math.acos(rawXMove / rawMove)
            rawTurnTheta = rawMovingTheta - prevRawMovingTheta
            estMovingTheta = prevMatchedMovingTheta + rawTurnTheta
        else:
            if rawYMove > 0:
                rawMovingTheta = math.acos(rawXMove / rawMove)  # between -pi and +pi
            else:
                rawMovingTheta = -math.acos(rawXMove / rawMove)
            estMovingTheta = None#没有上一帧的运动方向 没办法估算
    else:
        rawMovingTheta = None
        estMovingTheta = None

    return estimatedReading, estMovingDist, estMovingTheta, rawMovingTheta

def updateTrajectory(matchedReading, xTrajectory, yTrajectory):
    x, y, theta, range = matchedReading['x'], matchedReading['y'], matchedReading['theta'], matchedReading['range']
    xTrajectory.append(x)
    yTrajectory.append(y)

def getMovingTheta(matchedReading, xTrajectory, yTrajectory):
    x, y, theta, range = matchedReading['x'], matchedReading['y'], matchedReading['theta'], matchedReading['range']
    prevX, prevY = xTrajectory[-1], yTrajectory[-1]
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

def processSensorData(sensorData, og, sm):
    # gtData = readJson("../DataSet/PreprocessedData/intel_corrected_log") #########   For Debug Only  #############
    count = 0
    plt.figure(figsize=(19.20, 19.20))
    colors = iter(cm.rainbow(np.linspace(1, 0, len(sensorData) + 1)))
    xTrajectory, yTrajectory = [], []
    for key in sorted(sensorData.keys()):
        count += 1
        print(count)
        if count == 1:
            #og.updateOccupancyGrid(sensorData[key])
            prevRawMovingTheta, prevMatchedMovingTheta = None, None
            matchedReading, confidence = sensorData[key], 1
            #prevGtReading = gtData[key]  #########   For Debug Only  #############
        else:
            currentRawReading = sensorData[key]
            estimatedReading, estMovingDist, estMovingTheta, rawMovingTheta = updateEstimatedPose(currentRawReading,
                prevMatchedReading, prevRawReading, prevRawMovingTheta, prevMatchedMovingTheta)
            matchedReading, confidence = sm.matchScan(estimatedReading, estMovingDist, estMovingTheta, count)
            prevRawMovingTheta = rawMovingTheta
            prevMatchedMovingTheta = getMovingTheta(matchedReading, xTrajectory, yTrajectory)
        #########   For Debug Only  #############
        #gtReading = gtData[key]
        #compareGT(currentRawReading, prevRawReading, matchedReading, prevMatchedReading, gtReading, prevGtReading)
        #prevGtReading = gtReading
        #########################################
        og.updateOccupancyGrid(matchedReading)
        updateTrajectory(matchedReading, xTrajectory, yTrajectory)
        prevMatchedReading, prevRawReading = matchedReading, sensorData[key]
        #if count == 100:
        #   break

    for i in range(len(xTrajectory)):
        plt.scatter(xTrajectory[i], yTrajectory[i], color=next(colors), s=35)
    plt.scatter(xTrajectory[0], yTrajectory[0], color='r', s=500)
    plt.scatter(xTrajectory[-1], yTrajectory[-1], color=next(colors), s=500)
    plt.plot(xTrajectory, yTrajectory)
    og.plotOccupancyGrid([-13, 20], [-25, 7], plotThreshold=False)

def readJson(jsonFile):
    with open(jsonFile, 'r') as f:
        input = json.load(f)
        return input['map']

def compareGT(rawCurr, rawPrev, matchCurr, matchPrev, gtCurr, gtPrev):
   
    dx_raw   = rawCurr['x'] - rawPrev['x']
    dy_raw   = rawCurr['y'] - rawPrev['y']
    #ScanMatcher 匹配后增量
    dx_match = matchCurr['x'] - matchPrev['x']
    dy_match = matchCurr['y'] - matchPrev['y']
    #误差 =两个增量的差的欧氏距离
    err = math.hypot(dx_match - dx_raw, dy_match - dy_raw)
    print(f"[GT] ΔSLAM vs ΔRaw error = {err:.3f} m")
    return err

def main():
    initMapXLength, initMapYLength, unitGridSize, lidarFOV, lidarMaxRange = 10, 10, 0.02, 2*np.pi, 10 # in Meters
    scanMatchSearchRadius, scanMatchSearchHalfRad, scanSigmaInNumGrid, wallThickness, moveRSigma, maxMoveDeviation, turnSigma, \
        missMatchProbAtCoarse, coarseFactor = 1.4, 0.25, 2, 5 * unitGridSize, 0.1, 0.25, 0.3, 0.15, 5
    sensorData = readJson("/path/to/your/DualSensorData.json")  # TODO: set this to your own data file
    numSamplesPerRev = len(sensorData[list(sensorData)[0]]['range'])  # Get how many points per revolution
    initXY = sensorData[sorted(sensorData.keys())[0]]
    og = OccupancyGrid(initMapXLength, initMapYLength, initXY, unitGridSize, lidarFOV, numSamplesPerRev, lidarMaxRange, wallThickness)
    sm = ScanMatcher(og, scanMatchSearchRadius, scanMatchSearchHalfRad, scanSigmaInNumGrid, moveRSigma, maxMoveDeviation, turnSigma, missMatchProbAtCoarse, coarseFactor)
    processSensorData(sensorData, og, sm)

if __name__ == '__main__':
    main()