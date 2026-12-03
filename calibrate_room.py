
import cv2
from vision.zone_mapper import HomographyZoneMapper

SOURCE = r"datasets/airc_person/images/test/015_0001.jpg"

frame = cv2.imread(SOURCE)

if frame is None:
    raise FileNotFoundError(SOURCE)

mapper = HomographyZoneMapper(
    room_width=10.8,
    room_depth=7.6,
    n_zone_cols=2,
    n_zone_rows=3
)

success = mapper.calibrate_interactive(frame)

if success:

    mapper.save_calibration(
        "config/camera_calib_airc.json"
    )

    output = mapper.draw_zone_grid_on_frame(
        frame, alpha=1.0
    )

    cv2.imwrite("calibrated_zones.jpg", output)

    cv2.namedWindow(
        "Calibrated Room", cv2.WINDOW_NORMAL
    )

    cv2.resizeWindow("Calibrated Room", 1280, 720)
    cv2.imshow("Calibrated Room", output)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print("Calibration points:")
    print(mapper.calib_points)
