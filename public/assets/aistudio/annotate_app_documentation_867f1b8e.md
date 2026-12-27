# Annotate App Documentation

Welcome to the documentation for **Annotate App**—a platform for creating, managing, and augmenting Vision-Language Model (VLM) and computer vision datasets. This guide covers choosing the right dataset type, annotation best practices, structured data extraction, chain-of-thought reasoning, and image augmentation.

---

## 1. Choosing a Dataset Type

Your dataset type determines what your model outputs and how you annotate your data. The fastest way to choose a dataset type is to ask: **what does my application need the model to return?**

### 1.1 Bounding Boxes with Labels (Phrase Grounding)
* **Goal:** Locate specific objects or regions in an image based on natural language descriptions and return their spatial location as bounding boxes.
* **Use Cases:** Locate defects on a product, find specific items on a shelf, highlight regions matching a description.

### 1.2 Text Answers to Questions (Visual Question Answering - VQA)
* **Goal:** Answer questions about an image in natural language.
* **Use Cases:** "Is there a crack in this tile?", "How many pallets are in this image?", "What color is the warning label?"

### 1.3 Custom Formats (Freeform Text)
* **Goal:** Define custom annotation schemas tailored to your exact requirements (e.g., JSON, YAML, XML, CSV, code).
* **Use Cases:** Structured data extraction, database integration, automated pipelines, multi-task learning, and specialized domain workflows.

---

## 2. Dataset Types & Workflows

### 2.1 Phrase Grounding (Visual Grounding)
Phrase grounding localizes objects or regions in an image using natural language descriptions instead of rigid, pre-defined categories.

**How a VLM Processes Phrase Grounding:**
1. **Image Encoding:** A visual encoder (such as ResNet or Vision Transformer) extracts features at multiple scales, from edges and textures to object types and scenes.
2. **Text Encoding:** A language model converts your description into embeddings that capture meaning, word relationships, and attributes like color, size, and position.

**Applications:**
* **Augmented Reality:** Overlay information on objects identified by description (e.g., *"Show specs for the machine in the center"*).
* **Image Editing:** Select regions with text instead of manual tools (e.g., *"Mask the car in the background"*).
* **Autonomous Vehicles:** Localize traffic elements by description (e.g., *"The stop sign partially hidden by the tree"*).
* **Medical Imaging:** Connect radiology descriptions to image regions (e.g., *"The lesion in the upper right lobe"*).
* **Retail & Inventory:** Find products by description (e.g., *"The damaged package in the corner"* or *"All products with red labels"*).

**Workflow:** Create a phrase grounding dataset → upload images → annotate with text-linked bounding boxes → train.

---

### 2.2 Visual Question Answering (VQA)
VQA combines computer vision and natural language processing to answer questions about images in natural language.

* Use **VQA** when you need text answers.
* Use **Phrase Grounding** when you need spatial locations.

**Workflow:** Create a VQA dataset → upload images → annotate with question-answer pairs → train.

---

### 2.3 Freeform Text Datasets
Freeform text datasets let you create custom annotation formats that match your exact domain requirements. Rather than conforming to predefined structures, you define:
* **Custom data structures:** Design annotation formats specific to your domain.
* **Flexible schemas:** Mix and match different annotation types.
* **Novel vision tasks:** Experiment with new computer vision approaches.
* **Specialized workflows:** Build annotation pipelines for unique use cases.

**Applications:**
* **Research:** Novel CV approaches, experimental annotation strategies, multi-modal learning, and publishing new benchmarks.
* **Specialized Domains:** Medical diagnostic annotations, microscopy analysis, astronomical data, and manufacturing defect classification with custom quality metrics.
* **Advanced Applications:** Multi-task learning, hierarchical annotation relationships, and custom pipelines with domain-specific validation.

**Workflow:** Create a freeform text dataset → upload images → annotate with your custom text schema → train.

---

## 3. Structured Data Extraction

Structured data extraction is the practice of getting consistent, machine-readable output from your VLM instead of free-text answers. Because it builds on the **freeform text** dataset type, you can train models to produce JSON, YAML, XML, CSV, code, or any custom schema.

### When to Use Structured Extraction
* You need to **store results in a database** with specific columns.
* You are building an **automated pipeline** that processes many images.
* You need **consistent field names** across all predictions.
* Your use case involves **forms, documents, or checklists**.
* You want your model to **generate code** from visual input.

### Key Elements
1. **Annotations written in your target format:** Training examples show the model exactly what to output.
2. **A system prompt that specifies the schema:** The model is instructed to follow this format at inference.

> **Important:** The system prompt you use during **training** must match the one you use at **inference**. If they differ, the model may produce inconsistent or malformed output.

### Choosing & Designing Your Schema
* Choose a format based on how your downstream system consumes the output (e.g., JSON for APIs and nested data, YAML for configs, CSV for spreadsheets).
* Start with the minimum fields your application needs.
* Keep field names short, unambiguous, and use consistent value types.

### Annotation Examples
Annotations should contain **only** the structured output with no surrounding explanation.

**Good (JSON):**
```json
{"defect_found": true, "defect_type": "scratch", "location": "top edge", "severity": "low"}
```

**Good (YAML):**
```yaml
defect_found: true
defect_type: scratch
location: top edge
severity: low
```

**Avoid:**
```text
The image shows a scratch. Here is the result: {"defect_found": true, ...}
```

### Best Practices for Structured Output
* **Start with 50–100 annotated images** covering all expected output variations (positive cases, negative cases, different severities).
* **Use `temperature: 0.0` (and `do_sample: False`):** Deterministic decoding produces more consistent output structure.
* **Be consistent:** If you use `"low"` in some annotations and `"Low"` in others, the model will too.
* **Test with held-out images:** Verify output format on unseen images before deploying.
* **Avoid mixing formats:** Train each model on a single output format.

### Inference Example (Python)
```python
import json

# Initialize your model client
model = VisionModel(
    run_id="your-run-id",
    api_key="your-api-key",
)

result, error = model(
    source="product_image.jpg",
    user_prompt="Inspect this product for defects.",
    generation_config={
        "temperature": 0.0,   # deterministic output for consistent structure
        "do_sample": False
    }
)

if error is None:
    raw = result.result  # string output from the model
    data = json.loads(raw)

    print(f"Defect found: {data['defect_found']}")
    if data['defect_found']:
        print(f"Type: {data['defect_type']}")
        print(f"Location: {data['location']}")
        print(f"Severity: {data['severity']}")
else:
    print(f"Inference error: {error}")
```

---

## 4. Annotation Guide for VLM Training

Annotations are the training signal that teaches your VLM what to look for and how to respond. Annotation quality directly determines model quality.

### 4.1 Quality vs. Quantity
Fifty accurate, specific annotations outperform 500 inconsistent ones.
* **Be specific:** `"box"` gives the model almost nothing to work with. `"the small red box on the top shelf"` teaches color, size, position, and spatial relationships.
* **Be consistent:** If you label the same defect as `"scratch"` in half your images and `"surface damage"` in the other half, the model has to learn two representations for the same concept. Pick one term and use it everywhere.

> **Pre-Training Check:** Before starting a training run, review a random sample of 20–30 annotations to catch inconsistencies or formatting errors early.

### 4.2 Chain-of-Thought (CoT) Reasoning
For complex reasoning tasks, include step-by-step reasoning in your VQA annotations:
1. Prepend thinking tags (e.g., `<think>...</think>`) to the annotation answer text to teach the model to reason before producing a final answer.
2. At inference time, the model outputs `<think>...</think>` and `<answer>...</answer>` tags.
3. Your SDK or parser can separate these into independent `thinking` and `answer` fields.

### 4.3 Importing Existing Annotations
Annotate App supports standard annotation formats with **automatic coordinate conversion** during upload:
* **COCO:** Absolute pixel coordinates
* **YOLO:** Normalized center coordinates
* **Pascal VOC:** Absolute corner coordinates

### 4.4 AI-Assisted Annotation
Speed up labeling using built-in AI-assisted tools:
* **Auto-Captioning & Phrase Linking:** Press **`C`** to generate a caption for the current image, then press **`P`** to auto-link phrases to your drawn bounding boxes.
* *Tip:* For specialized domains, treat the generated caption as a starting draft and edit it with domain-specific terminology before linking phrases.
* **AI-Assisted Segmentation:** Combine standard tools (rectangle, polygon, paintbrush, freedraw) with AI-guided segmentation brushes to accelerate mask creation.

---

## 5. Image Augmentation

Image augmentation generates training variety from existing data by applying geometric, color, erasing, and mixing transforms. It reduces overfitting, improves generalization, and is especially valuable for small datasets (under 10,000 images) or restricted domains like medical imaging and rare defect detection.

### 5.1 Code-Based Augmentation
**Albumentations** is recommended for detection and segmentation tasks because it is fast, supports 70+ transforms, and transforms bounding boxes and masks in sync with the image. (Simpler libraries like Keras `ImageDataGenerator` work for basic classification but lack depth for detection/segmentation.)

#### Preserving Bounding Box Visibility
When applying crops or large shifts, some bounding boxes may end up mostly outside the frame. Use the `min_visibility` parameter (a default of **`0.3`** is recommended) to automatically drop partial annotations instead of training on misleading labels.

#### Synchronizing Segmentation Masks
Pass the mask alongside the image so transforms stay aligned:
```python
augmented = transform(image=image, mask=segmentation_mask)
augmented_mask = augmented["mask"]  # Transformed in sync with image
```

### 5.2 Platform (No-Code) Augmentation Workflow
1. **Set Up Your Dataset:** Upload images and import existing annotations (bounding boxes, polygons, or segmentation masks), or create new labels using Annotate App's annotation tools.
2. **Configure Augmentations:** In your pipeline/workflow builder, add an **Augmentations** node between your dataset and training nodes.
3. **Train & Evaluate:** Select your model architecture (e.g., RetinaNet, FasterRCNN, EfficientDet, YOLO variants, MaskRCNN, DeepLabV3). Augmentations apply automatically during training.
4. **Deploy:** Evaluate performance with confusion matrices and training graphs, then export trained models (e.g., TFLite for mobile or standard formats for cloud inference).

> **Key Takeaway:** Match transforms to your task and real-world deployment conditions. Start simple, measure validation metrics with training graphs, and add complexity only when performance improves.