"""
White Swan Data, face recognition on video.
Detects faces with RetinaFace, recognises five Harry Potter characters
with Facenet512, draws labelled boxes, writes an annotated video.
"""

import os
import time
import cv2
import numpy as np
from deepface import DeepFace

import config


def get_face_embedding(image_path):
    """Return a unit length fingerprint for the largest face in an image, or None."""
    results = DeepFace.represent(
        img_path=image_path,
        model_name=config.RECOGNITION_MODEL,
        detector_backend=config.DETECTOR_BACKEND,
        enforce_detection=False,
    )
    if not results:
        return None
    biggest = max(results, key=lambda r: r["facial_area"]["w"] * r["facial_area"]["h"])
    emb = np.array(biggest["embedding"], dtype=np.float32)
    return emb / np.linalg.norm(emb)


def build_reference_embeddings():
    """Build one averaged fingerprint per character from the reference photos."""
    embeddings = {}
    for name in os.listdir(config.REFERENCES_DIR):
        folder = os.path.join(config.REFERENCES_DIR, name)
        if not os.path.isdir(folder):
            continue
        vectors = []
        for filename in os.listdir(folder):
            emb = get_face_embedding(os.path.join(folder, filename))
            if emb is not None:
                vectors.append(emb)
        if vectors:
            averaged = np.mean(vectors, axis=0)
            averaged = averaged / np.linalg.norm(averaged)
            embeddings[name] = averaged
            print(f"  {name}: built from {len(vectors)} photos")
    return embeddings


def load_reference_embeddings():
    """Load cached fingerprints if present, otherwise build and cache them."""
    if os.path.exists(config.EMBEDDINGS_CACHE):
        print("loading cached reference embeddings")
        return np.load(config.EMBEDDINGS_CACHE, allow_pickle=True).item()
    print("no cache found, building reference embeddings from photos")
    embeddings = build_reference_embeddings()
    np.save(config.EMBEDDINGS_CACHE, embeddings)
    print(f"saved {config.EMBEDDINGS_CACHE}")
    return embeddings


def cosine_distance(a, b):
    """Distance between two unit length fingerprints, 0 is identical, 1 is unrelated."""
    return 1.0 - float(np.dot(a, b))


def identify_face(face_embedding, reference_embeddings):
    """Return the nearest character and its distance."""
    best_name = None
    best_dist = float("inf")
    for name, ref_emb in reference_embeddings.items():
        d = cosine_distance(face_embedding, ref_emb)
        if d < best_dist:
            best_dist = d
            best_name = name
    return best_name, best_dist


def annotate_frame(frame, reference_embeddings):
    """Detect, recognise, and draw boxes on a single frame."""
    results = DeepFace.represent(
        img_path=frame,
        model_name=config.RECOGNITION_MODEL,
        detector_backend=config.DETECTOR_BACKEND,
        enforce_detection=False,
    )
    for r in results:
        emb = np.array(r["embedding"], dtype=np.float32)
        emb = emb / np.linalg.norm(emb)
        name, dist = identify_face(emb, reference_embeddings)
        a = r["facial_area"]
        x, y, w, h = a["x"], a["y"], a["w"], a["h"]

        if dist < config.THRESHOLD:
            confidence = 1.0 - dist
            label = f"{name} {confidence:.0%}"
            colour = (0, 255, 0)
        else:
            label = None
            colour = (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x + w, y + h), colour, 2)
        if label is not None:
            cv2.putText(frame, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, colour, 2)
    return frame


def process_video():
    """Run the full pipeline over the input video and write the annotated output."""
    reference_embeddings = load_reference_embeddings()

    cap = cv2.VideoCapture(config.INPUT_VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"video: {width}x{height}, {fps:.0f} fps, {total} frames")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(config.OUTPUT_VIDEO, fourcc, fps, (width, height))

    start = time.time()
    frame_index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out.write(annotate_frame(frame, reference_embeddings))
        frame_index += 1
        if frame_index % 50 == 0:
            rate = frame_index / (time.time() - start)
            print(f"  {frame_index}/{total} frames, {rate:.1f} fps")

    cap.release()
    out.release()
    elapsed = time.time() - start
    print(f"done. {frame_index} frames in {elapsed:.0f}s, {frame_index/elapsed:.2f} fps")
    print(f"saved {config.OUTPUT_VIDEO}")


if __name__ == "__main__":
    process_video()
