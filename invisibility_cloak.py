import cv2
import numpy as np
import time

CAMERA_INDEX = 0

BACKGROUND_FRAMES = 30

H_TOLERANCE = 12
S_TOLERANCE = 90
V_TOLERANCE = 90

MIN_AREA = 500

ORB_FEATURES = 1200
MIN_GOOD_MATCHES = 12

background = None

selected_hsv = None

current_frame = None

pick_color_mode = False

show_mask = False

moving_camera_enabled = True

orb = cv2.ORB_create(
    nfeatures=ORB_FEATURES
)

bf = cv2.BFMatcher(
    cv2.NORM_HAMMING,
    crossCheck=False
)

def resize_if_needed(frame, max_width=960):

    height, width = frame.shape[:2]

    if width > max_width:

        scale = max_width / width

        new_width = int(width * scale)

        new_height = int(
            height * scale
        )

        frame = cv2.resize(
            frame,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA
        )

    return frame

def capture_background(cap):

    print()
    print("--------------------------------")
    print("BACKGROUND CAPTURE STARTED")
    print("--------------------------------")
    print("Camera ke saamne se hat jao.")
    print("Background ko stable rakho.")
    print()

    frames = []

    for i in range(BACKGROUND_FRAMES):

        ret, frame = cap.read()

        if not ret:
            continue

        frame = cv2.flip(
            frame,
            1
        )

        frame = resize_if_needed(
            frame
        )

        frames.append(
            frame.astype(
                np.float32
            )
        )

        progress = int(
            ((i + 1) / BACKGROUND_FRAMES)
            * 100
        )

        display = frame.copy()

        cv2.putText(
            display,
            f"Capturing Background... {progress}%",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        cv2.imshow(
            "Invisibility Cloak",
            display
        )

        print(
            f"\rBackground: {progress}%",
            end=""
        )

        key = cv2.waitKey(30) & 0xFF

        if key == 27:
            return None

    print()

    if len(frames) == 0:
        return None

    background = np.median(
        np.stack(frames),
        axis=0
    )

    background = np.clip(
        background,
        0,
        255
    ).astype(
        np.uint8
    )

    print("Background capture completed.")

    return background

def select_color(
    event,
    x,
    y,
    flags,
    param
):

    global selected_hsv
    global pick_color_mode
    global current_frame

    if event != cv2.EVENT_LBUTTONDOWN:
        return

    if current_frame is None:
        return

    height, width = current_frame.shape[:2]

    if x < 0 or x >= width:
        return

    if y < 0 or y >= height:
        return

    hsv_frame = cv2.cvtColor(
        current_frame,
        cv2.COLOR_BGR2HSV
    )

    radius = 8

    x1 = max(
        0,
        x - radius
    )

    y1 = max(
        0,
        y - radius
    )

    x2 = min(
        width,
        x + radius + 1
    )

    y2 = min(
        height,
        y + radius + 1
    )

    sample = hsv_frame[
        y1:y2,
        x1:x2
    ]

    selected_hsv = np.median(
        sample.reshape(
            -1,
            3
        ),
        axis=0
    ).astype(
        np.uint8
    )

    pick_color_mode = False

    print()
    print("--------------------------------")
    print("CLOAK COLOR SELECTED")
    print("--------------------------------")
    print(
        "HSV:",
        selected_hsv.tolist()
    )
    print()

def create_color_mask(
    frame,
    hsv_color
):

    if hsv_color is None:

        return np.zeros(
            frame.shape[:2],
            dtype=np.uint8
        )

    hsv = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2HSV
    )

    h = int(
        hsv_color[0]
    )

    s = int(
        hsv_color[1]
    )

    v = int(
        hsv_color[2]
    )

    h_low = h - H_TOLERANCE
    h_high = h + H_TOLERANCE

    s_low = max(
        0,
        s - S_TOLERANCE
    )

    s_high = min(
        255,
        s + S_TOLERANCE
    )

    v_low = max(
        0,
        v - V_TOLERANCE
    )

    v_high = min(
        255,
        v + V_TOLERANCE
    )

    if h_low < 0:

        lower1 = np.array(
            [0, s_low, v_low],
            dtype=np.uint8
        )

        upper1 = np.array(
            [h_high, s_high, v_high],
            dtype=np.uint8
        )

        lower2 = np.array(
            [180 + h_low, s_low, v_low],
            dtype=np.uint8
        )

        upper2 = np.array(
            [179, s_high, v_high],
            dtype=np.uint8
        )

        mask1 = cv2.inRange(
            hsv,
            lower1,
            upper1
        )

        mask2 = cv2.inRange(
            hsv,
            lower2,
            upper2
        )

        mask = cv2.bitwise_or(
            mask1,
            mask2
        )

    elif h_high > 179:

        lower1 = np.array(
            [h_low, s_low, v_low],
            dtype=np.uint8
        )

        upper1 = np.array(
            [179, s_high, v_high],
            dtype=np.uint8
        )

        lower2 = np.array(
            [0, s_low, v_low],
            dtype=np.uint8
        )

        upper2 = np.array(
            [h_high - 180, s_high, v_high],
            dtype=np.uint8
        )

        mask1 = cv2.inRange(
            hsv,
            lower1,
            upper1
        )

        mask2 = cv2.inRange(
            hsv,
            lower2,
            upper2
        )

        mask = cv2.bitwise_or(
            mask1,
            mask2
        )

    else:

        lower = np.array(
            [h_low, s_low, v_low],
            dtype=np.uint8
        )

        upper = np.array(
            [h_high, s_high, v_high],
            dtype=np.uint8
        )

        mask = cv2.inRange(
            hsv,
            lower,
            upper
        )

    return mask

def clean_mask(mask):

    kernel_small = np.ones(
        (3, 3),
        np.uint8
    )

    kernel_large = np.ones(
        (7, 7),
        np.uint8
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel_small
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel_large
    )

    mask = cv2.GaussianBlur(
        mask,
        (7, 7),
        0
    )

    return mask

def remove_small_objects(mask):

    binary = np.where(
        mask > 80,
        255,
        0
    ).astype(
        np.uint8
    )

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    clean = np.zeros_like(
        mask
    )

    for contour in contours:

        area = cv2.contourArea(
            contour
        )

        if area >= MIN_AREA:

            cv2.drawContours(
                clean,
                [contour],
                -1,
                255,
                thickness=cv2.FILLED
            )

    clean = cv2.GaussianBlur(
        clean,
        (7, 7),
        0
    )

    return clean

def align_background(
    background,
    current
):

    if background is None:
        return None, False

    gray_bg = cv2.cvtColor(
        background,
        cv2.COLOR_BGR2GRAY
    )

    gray_current = cv2.cvtColor(
        current,
        cv2.COLOR_BGR2GRAY
    )

    keypoints_bg, descriptors_bg = (
        orb.detectAndCompute(
            gray_bg,
            None
        )
    )

    keypoints_current, descriptors_current = (
        orb.detectAndCompute(
            gray_current,
            None
        )
    )

    if (
        descriptors_bg is None
        or descriptors_current is None
    ):

        return background.copy(), False

    try:

        matches = bf.knnMatch(
            descriptors_bg,
            descriptors_current,
            k=2
        )

    except cv2.error:

        return background.copy(), False

    good_matches = []

    for pair in matches:

        if len(pair) != 2:
            continue

        m, n = pair

        if m.distance < 0.70 * n.distance:

            good_matches.append(
                m
            )

    if len(good_matches) < MIN_GOOD_MATCHES:

        return background.copy(), False

    src_points = np.float32(
        [
            keypoints_bg[
                match.queryIdx
            ].pt
            for match in good_matches
        ]
    ).reshape(
        -1,
        1,
        2
    )

    dst_points = np.float32(
        [
            keypoints_current[
                match.trainIdx
            ].pt
            for match in good_matches
        ]
    ).reshape(
        -1,
        1,
        2
    )

    try:

        H, status = cv2.findHomography(
            src_points,
            dst_points,
            cv2.RANSAC,
            5.0
        )

    except cv2.error:

        return background.copy(), False

    if H is None:

        return background.copy(), False

    height, width = current.shape[:2]

    try:

        aligned = cv2.warpPerspective(
            background,
            H,
            (width, height)
        )

    except cv2.error:

        return background.copy(), False

    return aligned, True

def create_invisibility_effect(
    current,
    background,
    mask
):

    alpha = mask.astype(
        np.float32
    ) / 255.0

    alpha = cv2.GaussianBlur(
        alpha,
        (5, 5),
        0
    )

    alpha = alpha[
        :,
        :,
        np.newaxis
    ]

    current_float = current.astype(
        np.float32
    )

    background_float = background.astype(
        np.float32
    )

    result = (
        current_float * (1.0 - alpha)
        +
        background_float * alpha
    )

    result = np.clip(
        result,
        0,
        255
    ).astype(
        np.uint8
    )

    return result

def draw_interface(
    frame,
    fps,
    color_selected,
    camera_aligned
):

    output = frame.copy()

    cv2.rectangle(
        output,
        (10, 10),
        (390, 155),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        output,
        f"FPS: {fps:.1f}",
        (25, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    color_status = (
        "SELECTED"
        if color_selected
        else "NOT SELECTED"
    )

    cv2.putText(
        output,
        f"Cloak Color: {color_status}",
        (25, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (255, 255, 255),
        2
    )

    motion_status = (
        "ON"
        if moving_camera_enabled
        else "OFF"
    )

    cv2.putText(
        output,
        f"Moving Camera: {motion_status}",
        (25, 98),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (255, 255, 255),
        2
    )

    alignment_status = (
        "ALIGNED"
        if camera_aligned
        else "NORMAL"
    )

    cv2.putText(
        output,
        f"Background: {alignment_status}",
        (25, 128),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (255, 255, 255),
        2
    )

    cv2.putText(
        output,
        "C=Color | SPACE=Background | M=Motion | V=Mask | Q=Quit",
        (15, output.shape[0] - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 255, 255),
        1
    )

    return output

def main():

    global background
    global selected_hsv
    global current_frame
    global pick_color_mode
    global show_mask
    global moving_camera_enabled

    cap = cv2.VideoCapture(
        CAMERA_INDEX
    )

    if not cap.isOpened():

        print()
        print("ERROR: Camera open nahi ho raha.")
        print()
        print(
            "CAMERA_INDEX ko 0 rakho."
        )

        cap.release()

        return

    cap.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        1280
    )

    cap.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        720
    )

    window_name = (
        "Invisibility Cloak"
    )

    cv2.namedWindow(
        window_name
    )

    cv2.setMouseCallback(
        window_name,
        select_color
    )

    print()
    print("====================================")
    print("       INVISIBILITY CLOAK")
    print("====================================")
    print()

    background = capture_background(
        cap
    )

    if background is None:

        print(
            "Background capture failed."
        )

        cap.release()

        cv2.destroyAllWindows()

        return

    print()
    print("Controls:")
    print("C     = Select cloak color")
    print("SPACE = Capture background again")
    print("R     = Reset color")
    print("M     = Moving camera ON/OFF")
    print("V     = Show mask")
    print("Q     = Quit")
    print()

    previous_time = time.time()

    fps = 0

    while True:

        ret, frame = cap.read()

        if not ret:

            print(
                "Camera frame read failed."
            )

            break

        frame = cv2.flip(
            frame,
            1
        )

        frame = resize_if_needed(
            frame
        )

        current_frame = frame.copy()

        if pick_color_mode:

            display = frame.copy()

            cv2.rectangle(
                display,
                (0, 0),
                (
                    display.shape[1],
                    55
                ),
                (0, 0, 0),
                -1
            )

            cv2.putText(
                display,
                "CLICK ON YOUR CLOAK TO SELECT COLOR",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 255),
                2
            )

            cv2.imshow(
                window_name,
                display
            )

            key = (
                cv2.waitKey(1)
                & 0xFF
            )

            if (
                key == ord('q')
                or key == 27
            ):

                break

            continue

        aligned_background = (
            background.copy()
        )

        camera_aligned = False

        if moving_camera_enabled:

            (
                aligned_background,
                camera_aligned
            ) = align_background(
                background,
                frame
            )

        mask = create_color_mask(
            frame,
            selected_hsv
        )

        mask = clean_mask(
            mask
        )

        mask = remove_small_objects(
            mask
        )

        if selected_hsv is not None:

            result = (
                create_invisibility_effect(
                    frame,
                    aligned_background,
                    mask
                )
            )

        else:

            result = frame.copy()

            cv2.putText(
                result,
                "Press C and click on your cloak",
                (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

        if show_mask:

            result = cv2.cvtColor(
                mask,
                cv2.COLOR_GRAY2BGR
            )

        current_time = time.time()

        elapsed = (
            current_time
            -
            previous_time
        )

        if elapsed > 0:

            instant_fps = (
                1.0 / elapsed
            )

            fps = (
                0.9 * fps
                +
                0.1 * instant_fps
            )

        previous_time = current_time

        result = draw_interface(
            result,
            fps,
            selected_hsv is not None,
            camera_aligned
        )

        cv2.imshow(
            window_name,
            result
        )

        key = (
            cv2.waitKey(1)
            & 0xFF
        )

        if (
            key == ord('q')
            or key == 27
        ):

            break

        elif key == ord('c'):

            pick_color_mode = True

            print()
            print(
                "COLOR SELECTION MODE"
            )
            print(
                "Orange cloak ke center par"
                " LEFT CLICK karo."
            )
            print()

        elif key == ord('r'):

            selected_hsv = None

            print(
                "Cloak color reset."
            )

        elif key == 32:

            new_background = (
                capture_background(
                    cap
                )
            )

            if new_background is not None:

                background = (
                    new_background
                )

                print(
                    "Background updated."
                )

        elif key == ord('m'):

            moving_camera_enabled = (
                not moving_camera_enabled
            )

            print(
                "Moving camera:",
                moving_camera_enabled
            )

        elif key == ord('v'):

            show_mask = (
                not show_mask
            )

            print(
                "Mask view:",
                show_mask
            )

    cap.release()

    cv2.destroyAllWindows()

    print()
    print(
        "Invisibility Cloak closed."
    )

if __name__ == "__main__":

    main()
