## What I built in this project

VidEx was a team project. This fork is my copy, and this section records exactly what I wrote so the work is attributable.

I built the vision and frame side of the ingestion pipeline: turning a video into quality-filtered, SigLIP-embedded frames that land in the same vector space as the transcript, so a search can hit a moment in the video and not just a sentence in the transcript.

- `modules/vision.py` — `SemanticVisionProcessor`. Samples 8 timestamps per 30-second transcript chunk with `np.linspace`, seeks OpenCV to each, then quality-filters: mean brightness for black frames, Laplacian variance for blur, and a 64-bit DCT perceptual hash against the last kept frame for duplicates. Surviving frames are converted to RGB and embedded with SigLIP into `VisualChunk(video_id, chunk_index, timestamp, embedding)`.
- `modules/embeddings.py` — `EmbeddingManager`: SigLIP text and image encoders in one shared space, L2-normalised 768-dim vectors, SHA-256 disk caches, lazy model load with eager preload at startup.
- `config.py` — the frame-selection constants: 8 frames per chunk, black / blur / duplicate thresholds, 30s chunks with 5s overlap, `google/siglip-base-patch16-224`, 768 dimensions.
- `schemas.py` — `TranscriptChunk` and `VisualChunk`.

Result: up to 8 quality-filtered frames per 30-second chunk, each with its own SigLIP embedding, in the same vector space as the text embeddings.

**What I did not build**: the Whisper transcription pipeline, the Qdrant dual-index retrieval and fusion, and the frontend.
