import time
import cv2
import imageio

from detector import BASE_DIR, load_model, process_frame, draw_status

VIDEO_PATH = BASE_DIR / "videos" / "fire_smoke_test_4.mp4"

OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_PATH = OUTPUT_DIR / f"{VIDEO_PATH.stem}_detected.mp4"

WINDOW_NAME = "FireSmoke AI - Video Detection"

DISPLAY_WIDTH = 960
DISPLAY_HEIGHT = 540


def run_video():

    if not VIDEO_PATH.exists():
        raise FileNotFoundError(
            f"Vidéo introuvable : {VIDEO_PATH}"
        )

    model = load_model()

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError(
            "Impossible d'ouvrir la vidéo originale."
        )

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not fps or fps <= 0:
        fps = 25.0

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    src_width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    src_height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    width = src_width - (src_width % 2)
    height = src_height - (src_height % 2)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    writer = imageio.get_writer(
        str(OUTPUT_PATH),
        fps=fps,
        codec="libx264",
        macro_block_size=1,
        ffmpeg_params=[
            "-crf", "18",
            "-preset", "slow",
            "-pix_fmt", "yuv420p"
        ]
    )

    cv2.namedWindow(
        WINDOW_NAME,
        cv2.WINDOW_NORMAL
    )

    cv2.resizeWindow(
        WINDOW_NAME,
        DISPLAY_WIDTH,
        DISPLAY_HEIGHT
    )

    frame_count = 0
    start_time = time.perf_counter()

    print("\nTraitement vidéo démarré...")
    print(f"Dimensions : {width} x {height}")
    print(f"FPS original : {fps}")
    print(f"Total Frames : {total_frames}")

    try:

        while cap.isOpened():

            success, frame = cap.read()

            if not success:
                break

            if frame.shape[1] != width or frame.shape[0] != height:

                frame = cv2.resize(
                    frame,
                    (width, height),
                    interpolation=cv2.INTER_AREA
                )

            annotated, counts = process_frame(
                model,
                frame
            )

            annotated = draw_status(
                annotated,
                counts
            )

            rgb_frame = cv2.cvtColor(
                annotated,
                cv2.COLOR_BGR2RGB
            )
            writer.append_data(rgb_frame)

            display_frame = cv2.resize(
                annotated,
                (DISPLAY_WIDTH, DISPLAY_HEIGHT),
                interpolation=cv2.INTER_AREA
            )

            cv2.imshow(
                WINDOW_NAME,
                display_frame
            )

            frame_count += 1

            if frame_count % 100 == 0:

                progress = (
                    frame_count / total_frames * 100
                    if total_frames > 0 else 0
                )

                print(
                    f"Frames : {frame_count}/{total_frames} "
                    f"({progress:.1f}%)"
                )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:

                print("Traitement interrompu.")
                break

    finally:

        cap.release()
        writer.close()
        cv2.destroyAllWindows()

    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 45)
    print("TRAITEMENT TERMINÉ")
    print("=" * 45)

    print("Vidéo originale :", VIDEO_PATH)
    print("Vidéo résultat :", OUTPUT_PATH)

    print(
        f"Frames traitées : {frame_count}/{total_frames}"
    )

    print(
        f"Temps de traitement : {elapsed:.2f} secondes"
    )

    if elapsed > 0:

        print(
            f"FPS de traitement : {frame_count / elapsed:.2f}"
        )

    if OUTPUT_PATH.exists() and OUTPUT_PATH.stat().st_size > 0:

        check = cv2.VideoCapture(
            str(OUTPUT_PATH)
        )

        if check.isOpened():

            saved_frames = int(
                check.get(cv2.CAP_PROP_FRAME_COUNT)
            )

            print("\nVérification du fichier : OK")
            print("Frames enregistrées :", saved_frames)

        else:

            print(
                "\nAttention : impossible de relire la vidéo générée."
            )

        check.release()

    else:

        print(
            "\nErreur : la vidéo résultat n'a pas été créée."
        )


if __name__ == "__main__":
    run_video()