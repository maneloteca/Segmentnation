# Dataset Foundry (Local-First Edition)

A guided, dark-mode image dataset studio that turns raw local image uploads into clean, annotated, training-ready datasets for **LoRA fine-tuning**, **image classification**, and **object detection**. It pairs AI analysis and drafting (powered by Google AI models out of the box, with optional OpenAI-compatible endpoint support) with full manual curation, folder organization, caption editing, interactive bounding-box drawing, and structured ZIP export. (Google Drive integration has been completely removed per your preference).

## User Review & Critical Decisions

- **Confirmed — Local-First Ingest**: Accepts local file drops, folder select (`webkitdirectory`), and batch image uploads (`PNG`, `JPG`, `WEBP`, `AVIF`), storing raw image blobs and project state securely in browser storage (`IndexedDB`).
- **Confirmed — Dataset formats**: Full support for **LoRA / fine-tuning** (paired images + `.txt` captions + starter config), **Image Classification** (`train/val/test` class subfolders + CSV/JSON), and **Object Detection** (YOLO `.txt` + `data.yaml` and COCO JSON).
- **Confirmed — Annotation depth**: AI drafts dataset-type recommendations, folder suggestions, captions, class labels, and bounding boxes, while users retain full manual control to edit text, reassign folders/classes, and draw, move, resize, or delete bounding boxes directly on the canvas.
- **Confirmed — Visual style**: Dark precision studio featuring a crisp high-density image grid, sharp hairline dividers, tabular numerals, and no Google Drive clutter.
- **AI Provider Handling**: Google AI (`gemini-helium`) is pre-configured on the server and works immediately with no key entry required. For custom OpenAI-compatible providers (such as OpenAI, OpenRouter, Ollama, or vLLM), an optional **AI Provider** drawer lets users supply a base URL, model name, and key for the current session, proxied safely through the backend to avoid browser CORS errors.

## 1. Overview & Core Concept

- **What It Does**: Walks a creator or ML practitioner through five focused stages — **Ingest → Analyze → Organize → Annotate → Export** — transforming uncurated photos into validated, training-ready machine learning datasets.
- **Target Audience**: Indie AI creators training character/style LoRAs, computer vision engineers assembling classification or detection benchmarks, and small teams preparing internal image collections without wrestling with scattered Python scripts.
- **Key Value**: Removes the guesswork at the start of dataset creation. Instead of forcing you to pick a format blindly, the studio visually inspects your actual images, recommends the strongest dataset use cases, flags specific visual gaps you should fill, guides your annotation rules, and packages the exact folder layout expected by popular trainers.

## 2. User Experience & Visual Design

### Key User Flows

1. **Ingest (Zero-State to Collection)**
   - Opens directly into the dark workspace showing a clean drop zone for local images or folders.
   - As images arrive, client-side inspection immediately captures dimensions, aspect ratio, file size, format, duplicate checksums, and low-resolution flags — populating the crisp contact-sheet grid with instant filtering and sorting.

2. **Analyze & Recommend (AI Dataset Discovery)**
   - Triggering **Analyze Collection** sends representative thumbnails and collection statistics to the active AI model (Gemini by default, or your configured OpenAI-compatible endpoint).
   - The view presents clear suitability cards comparing **LoRA / Fine-Tuning**, **Image Classification**, and **Object Detection**, explaining *why* the current images fit (or fall short of) each task, estimated readiness, strengths, and concrete issues detected.
   - Clicking **Use this format** locks in the project's target mode and unlocks tailored guidance for the next stages.

3. **Curate & Organize (Gap Guidance & Folder Structure)**
   - Displays an **AI Gap & Collection Checklist** tailored to the chosen dataset type.
   - Proposes a clean folder tree based on the target format and offers **Auto-Organize with AI** alongside drag-and-drop and bulk move actions.
   - Users can adjust split ratios (`80/10/10`, `70/20/10`, or custom) with balanced class counts rendered via clean tabular bars.

4. **Annotate & Caption (Interactive Labeling Studio)**
   - Opens a focused split workbench: compact thumbnail filmstrip/queue on the left, full-resolution image canvas in the center, and a contextual inspector on the right.
   - **LoRA Mode**: Batch AI caption drafting, editable caption editor, trigger-word prefixer, bulk find/replace, and caption quality warnings.
   - **Classification Mode**: AI-suggested class assignment with rationale, one-click keyboard shortcuts (`1`–`9`) for rapid triage, and filterable queue.
   - **Object Detection Mode**: Interactive canvas supporting click-and-drag bounding-box creation, corner-handle resizing, box dragging, label switching, AI auto-detect box drafting, and deletion (`Delete`/`Backspace`).

5. **Validate & Export (Pre-Flight Check & Packaging)**
   - Runs automated dataset health checks: unannotated/uncaptioned items, empty classes, duplicate hashes, extreme aspect ratios, tiny resolutions, and train/val split balance.
   - Lets the user inspect a live **Export Tree Preview** and sample output files before generating the archive.
   - Builds a real downloadable **ZIP archive** directly in the browser (`jszip`).

### Visual Identity & Theme

- **Aesthetic Direction**: Dark precision studio inspired by modern color-grading and developer inspection suites — calm, high-contrast, utilitarian, with images as the undisputed focal point.
- **Color Palette & Mood (60 / 30 / 10 discipline)**:
  - *60% Dominant Neutral Canvas*: Deep obsidian slate (`#0B0D10`) behind grids and image viewports so color accuracy in user photography stays true.
  - *30% Structural Surfaces*: Elevated charcoal (`#12161C`) panels and sidebars separated by crisp hairline borders (`#222831`), paired with soft slate primary text (`#F1F5F9`) and muted secondary metadata (`#8E98A8`).
  - *10% Precision Accent*: Controlled cobalt blue (`#3B82F6`) reserved strictly for primary actions, active workflow steps, and selected bounding boxes/tabs.
- **Typography & Hierarchy**:
  - *Display & Navigation*: `Plus Jakarta Sans` (SemiBold 600) for crisp studio headers and step titles.
  - *UI Controls & Reading*: `DM Sans` (Regular 400 / Medium 500) for scannable guidance checklists and controls.
  - *Metrics & Coordinates*: `JetBrains Mono` with `tabular-nums` for image resolutions, counts, split ratios, and bounding-box coordinates.

## 3. Technical Architecture & Data Strategy

- **Browser Storage (`IndexedDB`) & Client ZIP Export**: Stores image blobs and annotations locally in IndexedDB for fast access and privacy, and compiles ZIP packages in-memory using `jszip`.
- **Server-Side AI Proxy (`server.ts`)**: Proxies requests to Google GenAI (`gemini-helium`) via `@google/genai` or OpenAI-compatible custom endpoints with strict JSON schemas.
