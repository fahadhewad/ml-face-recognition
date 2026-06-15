# Face Recognition on Video

Draws a box around every face in a video and labels five characters from the first
Harry Potter film, Harry, Ron, Hermione, McGonagall, and Snape. Named faces get a
green box with a confidence score, anyone it cant confidently place gets a plain red box.

## How it works

RetinaFace finds the faces, Facenet512 turns each one into a 512 number fingerprint,
both through DeepFace. Each character has 5 reference photos averaged into
a single fingerprint. Every face in the video is matched against those five by cosine
distance, and takes a name if the nearest one is under a fixed threshold.

## Layout

    references/                reference photos, one folder per character
    reference_embeddings.npy   cached fingerprints, built on first run
    recognise_faces.py         script
    config.py                  settings, threshold and paths
    requirements.txt           pinned versions

## Run it

    pip install -r requirements.txt
    python recognise_faces.py

Input video goes in the project root as nimbus.mp4, output lands in output.mp4. The
first run builds the fingerprints from the photos and caches them, every run after
loads the cache and skips straight to the video.

Rendered output is on Google Drive: https://drive.google.com/file/d/1DY50PihgwacF3L5nvtI2BlkbctxCMy0z/view?usp=sharing#
Images used for fingerprints: https://drive.google.com/file/d/1alcOoLgJLmHLqlOfM1mb0dqpSxwclHJE/view?usp=sharing

## Accuracy

Measured on 30 hand labelled frames from across the clip, sweeping the threshold to
see the precision recall tradeoff.

| Threshold | Precision | Recall |
| --- | --- | --- |
| 0.40 | 1.00 | 0.63 |
| 0.45 | 1.00 | 0.69 |
| 0.50 | 1.00 | 0.80 |
| 0.55 | 0.97 | 0.82 |
| 0.60 | 0.97 | 0.82 |

I went with 0.50, the loosest threshold that still gets every name right. At that
setting it names about four in five character faces and never puts a wrong name on
one. The misses are mostly profile shots, motion blur, and partly hidden faces.

## Considerations

- When choosing images for the fingerprint average, I made sure to use different expressions and clear pictures. When choosing images for Snape and Gonagall, I allowed images from different movies as their face didnt change much in their adulthood. But, for the kids I made sure to use images from the same time/age as from the clip.
- The accuracy numbers from from 30 frames, which is a small sample. Mcgonagall and Snape barely appear in the clip so their individual scores are not well measured even though the overall figures are good.
- The detector occasionally boxes things that are not faces. These get a red box and no name so they never produce a wrong label, but still, false detections.
- A single threshold is used for every character. If some characters turn out consistently harder, per character thresholds can be adjusted.