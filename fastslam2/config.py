# TODO: point this at your own data directory (see README: "Configuring your own data paths")
DATA_ROOT = "/path/to/your/data"

# Names of specific recording sessions / sub-runs under DATA_ROOT.
# TODO: set these to your own recording folder names
RECORDING_NAME = "your_recording_name"

RECORDING_NAME2 = "recordings_22082025"
RECORDING_NAME3 = "recordings_26082025"
SAVEDFILE1 = "16-57-20"
SAVEDFILE2 = "16-58-12"

SAVEDFILE11 = "14-04-05"
SAVEDFILE12 = "14-12-15"
SAVEDFILE3 = "14-17-26"

# NOTE: Fastslam.py / experiments/Fastslam_test.py / experiments/Fastslam_interpolation.py /
# get_scan_points.py import RECORDING_NAME1 (and Fastslam.py also imports SAVEDFILE9), but
# neither name was actually defined in the original script -- this looks like a leftover
# from an in-progress refactor upstream. Placeholders are added below so the imports don't
# crash; set them to whichever recording/sub-run you want those scripts to use.
RECORDING_NAME1 = "your_recording_name"  # TODO: was undefined in the original script
SAVEDFILE9 = "your_subrun_name"          # TODO: was undefined in the original script
