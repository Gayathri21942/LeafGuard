# LEAFGUARD

## Cloud-Based Plant Leaf Disease Detection and Crop Health Management System

---

**A Final-Year Project Report**

| | |
|---|---|
| **Project Title** | LeafGuard: Cloud-Based Plant Leaf Disease Detection and Crop Health Management System |
| **Submitted By** | Gayathri R. — [Roll Number] |
| **Department** | Department of Computer Science & Engineering (Artificial Intelligence & Machine Learning) |
| **Degree** | Bachelor of Engineering / Bachelor of Technology |
| **College / University** | [College Name], [University Name] |
| **Academic Year** | 2026–2027 |
| **Base Reference** | Modernized from the open-source PyTorch CNN prototype `manthan89-py/Plant-Disease-Detection` (PlantVillage, 39 classes) |

---

## CERTIFICATE

This is to certify that the project report titled **"LeafGuard: Cloud-Based Plant Leaf Disease Detection and Crop Health Management System"** is a bonafide record of the work carried out by **Gayathri R.** under my supervision. The work reported herein has not been submitted elsewhere for the award of any degree or diploma.

| | |
|---|---|
| Project Guide | ____________________ |
| Head of Department | ____________________ |
| Date | ____________ |

## DECLARATION

I hereby declare that the work presented in this report is my own, except where duly acknowledged. All sources of information have been cited, and no part of this work has been submitted for any other award.

**Gayathri R.**
[Roll Number]

---

## ABSTRACT

Plant leaf diseases cause substantial yield losses in agriculture worldwide, and early detection is critical to timely intervention. Conventional diagnosis depends on scarce agronomic expertise, particularly in rural regions where farmers lack access to plant pathologists. This project presents **LeafGuard**, a full-stack, cloud-deployable web application that automates leaf disease identification and integrates it into a farmer-facing crop management workflow.

The system is built upon a modernized PyTorch implementation of the well-known `Plant-Disease-Detection` prototype, fine-tuning an EfficientNet-B0 convolutional neural network on the PlantVillage dataset comprising 55,448 leaf images across 39 classes. The trained model achieved a validation accuracy of **99.89%** over 10 training epochs on a GPU accelerator. Inference runs on CPU-only cloud infrastructure through a FastAPI backend that preprocesses uploads to 224×224 RGB tensors, applies ImageNet normalization, and returns calibrated top-3 softmax predictions enriched with structured disease metadata — description, prevention measures, and recommended treatment — for all 39 classes. A configurable low-confidence threshold rejects non-leaf and ambiguous inputs, including a dedicated `Background_without_leaves` class.

Beyond inference, LeafGuard provides farmer authentication (JWT-secured registration and login with bcrypt password hashing), a relational PostgreSQL database managed through SQLAlchemy ORM with three normalized tables (`users`, `farmer_crops`, `scan_history`), persistent scan logging with uploaded-image storage (local filesystem or Cloudinary), and a responsive React + TypeScript + Tailwind dashboard for crop inventory management and disease history filtering. The application is containerized in a multi-stage, CPU-only PyTorch Dockerfile and is verified by an automated pytest suite of 95 tests covering tensor shapes, probability bounds, API edge cases, metadata integrity, and end-to-end inference accuracy.

**Keywords:** plant disease detection, convolutional neural networks, EfficientNet, PlantVillage, FastAPI, React, PostgreSQL, SQLAlchemy, JWT authentication, Docker, cloud deployment, precision agriculture.

---

## TABLE OF CONTENTS

- **Certificate**
- **Declaration**
- **Abstract**
- **Chapter 1 — Introduction**
- **Chapter 2 — Literature Survey & Existing System Analysis**
- **Chapter 3 — Software Requirements Specification**
- **Chapter 4 — System Design & Architecture**
- **Chapter 5 — Implementation Details**
- **Chapter 6 — Software Testing & Results**
- **Chapter 7 — Conclusion & Future Enhancements**
- **References**
- **Appendices**

---

# CHAPTER 1 — INTRODUCTION

## 1.1 Background

Agriculture remains the primary livelihood for a large fraction of the global population, and crop productivity is persistently threatened by foliar diseases caused by fungi, bacteria, viruses, and abiotic stresses. The Food and Agriculture Organization estimates that plant diseases account for losses of 20–40% of global crop yield annually. Leaf-level symptoms — chlorosis, necrotic lesions, rust pustules, and mold growth — are among the earliest externally visible indicators of infection, making leaf imagery a natural input modality for automated diagnosis.

The emergence of deep learning, particularly convolutional neural networks (CNNs), has enabled image-based plant disease classification to reach superhuman accuracy on benchmark datasets. The PlantVillage dataset, comprising over 54,000 expert-labeled images of 38 crop–disease combinations (plus a background class), has become the de facto standard for this task.

Parallel to advances in model accuracy, the deployment of such models remains a practical challenge: most published prototypes expose only a bare inference script, with no user accounts, no persistence, no treatment guidance, and no path to public hosting. Bridging this gap — from a research prototype to a usable, cloud-hosted farmer application — is the central engineering problem addressed by this project.

## 1.2 Motivation

Field observations and prior surveys indicate that:

1. **Expert scarcity** — the ratio of plant pathologists to cultivated area is extremely low in developing regions; farmers often identify diseases only after irreversible crop damage.
2. **Prototype gap** — existing open-source disease detectors return only a class label and confidence score, leaving the farmer without actionable treatment guidance.
3. **No longitudinal record** — one-shot predictions provide no mechanism for tracking disease progression across a season or across plots.
4. **Accessibility** — solutions must be usable by non-technical users on low-end devices, which motivates a responsive web interface and CPU-only inference rather than local mobile ML.

## 1.3 Problem Statement

Given a photograph of a plant leaf, the system shall (a) classify it into one of 39 PlantVillage categories with calibrated confidence, (b) reject images that do not contain a leaf, (c) present the diagnosis together with agronomic guidance, and (d) persist the result in a farmer's personal scan history linked to their crop inventory — all delivered through a publicly accessible HTTPS web application requiring no local installation.

## 1.4 Objectives

1. Modernize and fine-tune an EfficientNet-B0 classifier for the 39-class PlantVillage taxonomy.
2. Design and implement a production-grade FastAPI inference service with input validation, softmax confidence scoring, and a low-confidence rejection mechanism.
3. Build a farmer management layer: secure authentication, crop inventory, and persistent scan history over a normalized relational schema.
4. Deliver a responsive, mobile-first React frontend usable by farmers with minimal digital literacy.
5. Containerize the full stack for one-click cloud deployment and verify correctness through an automated test suite.

## 1.5 Scope of the Project

**In scope:** single-leaf image classification; farmer accounts; crop inventory; scan history; treatment guidance for all 39 classes; CPU-only cloud inference; automated testing.

**Out of scope:** multi-leaf/batch field imaging, real-time video diagnosis, IoT sensor integration, payment/billing, and offline mobile inference (identified as future work in Chapter 7).

---

# CHAPTER 2 — LITERATURE SURVEY & EXISTING SYSTEM ANALYSIS

## 2.1 Review of CNNs in Precision Agriculture

Early work in automated plant disease detection employed hand-crafted features (color histograms, texture descriptors, SVM classifiers) with limited robustness. The introduction of deep CNNs transformed the field:

- **AlexNet / VGG-style transfer learning** — Mohanty, Hughes & Salathé (2016) demonstrated that transfer-learned CNNs on PlantVillage achieve >99% accuracy on held-out test images, establishing the dataset's utility.
- **GoogLeNet / Inception** — subsequent studies showed inception modules improve multi-scale feature extraction for lesion textures at modest parameter cost.
- **EfficientNet (Tan & Le, 2019)** — compound scaling of depth, width, and resolution yields state-of-the-art accuracy per parameter. EfficientNet-B0 (5.3M parameters) was selected for this project because it provides the best accuracy–compute trade-off for CPU-only cloud inference.
- **Vision Transformers (ViT)** — while competitive, their quadratic attention cost makes them impractical for CPU deployment at this scale.

Empirical evidence on PlantVillage consistently shows validation accuracies above 97–99% for fine-tuned CNNs; however, published figures derive from near-laboratory imagery and do not reflect field conditions (variable lighting, occlusion, non-leaf backgrounds) — motivating the low-confidence rejection mechanism implemented here.

## 2.2 Existing System Analysis

| Aspect | `manthan89-py/Plant-Disease-Detection` (base) | LeafGuard (proposed) |
|---|---|---|
| Model | CNN classifier, 38 classes | EfficientNet-B0, 39 classes (+ background) |
| Inference UI | Gradio demo / script | Responsive React web app, camera capture |
| User accounts | None | JWT auth, bcrypt hashing |
| Persistence | None (ephemeral) | PostgreSQL: crops, scan history |
| Image storage | Temporary | Local / Cloudinary abstraction |
| Treatment guidance | Class label only | Structured remedy for all 39 classes |
| Low-confidence handling | None | Threshold + background-class rejection |
| Deployment | Notebook | Multi-stage CPU-only Dockerfile, managed DB |
| Testing | None reported | 95-test pytest suite |
| Validation accuracy | ~99% (reported) | 99.89% (verified, 10 epochs) |

## 2.3 Justification of Design Choices

- **EfficientNet-B0**: chosen over heavier backbones (B3/B7) to keep CPU inference latency acceptable (~1–3 s/image) on free-tier cloud instances.
- **FastAPI**: asynchronous request handling, automatic OpenAPI documentation, and native multipart file validation.
- **SQLAlchemy 2.0 ORM + Alembic**: typed declarative mappings, database-agnostic (SQLite in development, PostgreSQL in production), versioned schema migrations.
- **JWT (python-jose) + bcrypt**: stateless authentication suitable for horizontal scaling; bcrypt provides adaptive password hashing resistant to brute force.
- **React + Vite + Tailwind**: component-based SPA producing a ~150 KB bundle, mobile-first responsive layout.
- **Cloudinary storage abstraction**: decouples image persistence from the compute container, which is essential on ephemeral PaaS instances where local disk is wiped on redeploy.

---

# CHAPTER 3 — SOFTWARE REQUIREMENTS SPECIFICATION

## 3.1 Functional Requirements

| ID | Requirement | Priority |
|---|---|---|
| FR-1 | Accept leaf image upload (drag-drop, file picker, mobile camera) and return top-3 disease predictions | Must |
| FR-2 | Enrich each prediction with display name, description, prevention steps, and recommended supplement | Must |
| FR-3 | Reject or flag images below a confidence threshold or containing no leaf | Must |
| FR-4 | Register, log in, and log out farmers with name, email/phone, password, and farm location | Must |
| FR-5 | Allow farmers to add, view, update, and delete crops (crop name, plot name, planting date) | Must |
| FR-6 | Persist every authenticated scan: image, predicted disease, confidence, treatment, timestamp, linked crop | Must |
| FR-7 | Provide a dashboard filtering scan history by crop and health status | Must |
| FR-8 | Permit anonymous (unauthenticated) scanning without history persistence | Should |

## 3.2 Non-Functional Requirements

| ID | Requirement | Target |
|---|---|---|
| NFR-1 | Inference latency (CPU, single image) | ≤ 3 s |
| NFR-2 | Concurrent users | ≥ 5 on free-tier instance |
| NFR-3 | Availability | 99% during demo period |
| NFR-4 | Security | bcrypt hashing, JWT expiry, parameterized ORM queries, input validation |
| NFR-5 | Portability | Single-container deployment via Docker; 12-factor env configuration |
| NFR-6 | Data durability | Managed PostgreSQL; images in Cloudinary (survives redeploys) |
| NFR-7 | Usability | Responsive UI functional on ≥ 360 px viewports; no installation required |

## 3.3 Hardware & Software Stack

**Hardware:** development on Windows 11 workstation; training on Google Colab NVIDIA T4 GPU; production target is any x86_64 cloud instance with ≥ 1 GB RAM.

**Software:**

| Layer | Technology |
|---|---|
| ML framework | PyTorch ≥ 2.4, torchvision, timm-free EfficientNet-B0 |
| Backend | Python 3.11, FastAPI, Uvicorn, Pydantic v2 |
| Database | PostgreSQL (production) / SQLite (development), SQLAlchemy 2.0, Alembic |
| Auth | passlib[bcrypt], python-jose (JWT) |
| Storage | Local filesystem / Cloudinary SDK |
| Frontend | React 18, TypeScript, Vite, Tailwind CSS |
| Testing | pytest, pytest-cov, FastAPI TestClient |
| Deployment | Docker (multi-stage), Render/Railway blueprints |

---

# CHAPTER 4 — SYSTEM DESIGN & ARCHITECTURE

## 4.1 System Architecture

```mermaid
flowchart LR
    subgraph Client["Client (Browser)"]
        UI[React SPA<br/>Home / Auth / Dashboard]
    end
    subgraph Server["FastAPI Application Container"]
        API[API Layer<br/>routes.py · auth.py · crops.py]
        INF[Inference Service<br/>services/inference.py]
        STOR[Storage Service<br/>Local / Cloudinary]
        SEC[Security<br/>JWT · bcrypt]
    end
    subgraph Data["Persistence"]
        DB[(PostgreSQL<br/>users · farmer_crops · scan_history)]
        FS[(uploads/ or Cloudinary<br/>scan images)]
    end
    MODEL[(EfficientNet-B0<br/>checkpoints/leafguard.pt)]

    UI -- HTTPS/JSON --> API
    API --> SEC
    API --> INF --> MODEL
    API --> DB
    API --> STOR --> FS
    FS -. /uploads static .-> API
```

The frontend is served as static assets by the same container (FastAPI mounts `frontend/dist` at `/`), yielding a single-deployable unit. All externalized state — database, image store, secrets — is injected via environment variables per the twelve-factor methodology.

## 4.2 Data Flow Diagrams

### Level 0 — Context Diagram

```mermaid
flowchart LR
    Farmer((Farmer)) -->|upload leaf photo| SYS[LeafGuard System]
    SYS -->|diagnosis + treatment| Farmer
    SYS -->|persist| DB[(Cloud Database)]
    SYS -->|store image| STORE[(Image Storage)]
```

### Level 1 — Process Decomposition

```mermaid
flowchart TD
    A[1. Receive image upload] --> B[2. Validate & decode<br/>MIME, size ≤ 15 MB, RGB conversion]
    B --> C[3. Preprocess<br/>resize 224×224, ImageNet normalize]
    C --> D[4. Inference<br/>EfficientNet-B0 forward pass]
    D --> E[5. Post-process<br/>softmax, top-3, low-confidence check]
    E --> F[6. Enrich<br/>join disease_info.json metadata]
    F --> G{7. Authenticated?}
    G -- Yes --> H[8. Save image + ScanHistory row]
    G -- No --> I[9. Return prediction only]
    H --> J[10. Return JSON response]
    I --> J
```

## 4.3 Entity–Relationship Diagram

```mermaid
erDiagram
    USERS ||--o{ FARMER_CROPS : grows
    USERS ||--o{ SCAN_HISTORY : performs
    FARMER_CROPS |o--o{ SCAN_HISTORY : "linked to (nullable)"

    USERS {
        int id PK
        string full_name
        string email UK
        string phone_number
        string hashed_password
        string location
        datetime created_at
    }
    FARMER_CROPS {
        int id PK
        int user_id FK
        string crop_name
        string plot_name
        date planted_date
        datetime created_at
    }
    SCAN_HISTORY {
        int id PK
        int user_id FK
        int crop_id FK "nullable"
        string image_url
        string predicted_disease
        float confidence_score
        bool is_healthy
        text treatment
        datetime scanned_at
    }
```

## 4.4 Relational Schema

**Table: `users`**

| Column | Type | Constraints |
|---|---|---|
| id | INTEGER | PK, autoincrement |
| full_name | VARCHAR(120) | NOT NULL |
| email | VARCHAR(255) | NOT NULL, UNIQUE, INDEXED |
| phone_number | VARCHAR(32) | NULL |
| hashed_password | VARCHAR(255) | NOT NULL |
| location | VARCHAR(255) | NULL |
| created_at | TIMESTAMP | NOT NULL, default now() |

**Table: `farmer_crops`**

| Column | Type | Constraints |
|---|---|---|
| id | INTEGER | PK |
| user_id | INTEGER | FK → users.id ON DELETE CASCADE, INDEXED |
| crop_name | VARCHAR(120) | NOT NULL |
| plot_name | VARCHAR(120) | NULL |
| planted_date | DATE | NULL |
| created_at | TIMESTAMP | NOT NULL |

**Table: `scan_history`**

| Column | Type | Constraints |
|---|---|---|
| id | INTEGER | PK |
| user_id | INTEGER | FK → users.id ON DELETE CASCADE, INDEXED |
| crop_id | INTEGER | FK → farmer_crops.id ON DELETE SET NULL, INDEXED |
| image_url | VARCHAR(512) | NOT NULL |
| predicted_disease | VARCHAR(120) | NOT NULL |
| confidence_score | FLOAT | NOT NULL |
| is_healthy | BOOLEAN | NOT NULL |
| treatment | TEXT | NULL |
| scanned_at | TIMESTAMP | NOT NULL, INDEXED |

**Design justifications:** `crop_id` is nullable with `SET NULL` so scans of unlogged plants survive crop deletion; `scanned_at` is indexed to support chronological history queries; `email` is unique-indexed for O(log n) login lookups; all foreign keys are indexed for join performance.

---

# CHAPTER 5 — IMPLEMENTATION DETAILS

## 5.1 Machine Learning Module

**Model.** EfficientNet-B0 (ImageNet-pretrained) with the classification head replaced by `Dropout → Linear(1280, 39)`. Weights live at `checkpoints/leafguard.pt` and are loaded once at startup; the service degrades gracefully (HTTP 503 on `/predict`) if absent.

**Preprocessing pipeline** (`model/preprocess.py`):

- Decode: `PIL.Image.open` → `.convert("RGB")` — handles RGBA and grayscale uploads uniformly.
- Validation resize: shortest-side resize preserving aspect ratio, center crop to 224×224.
- Normalization: ImageNet channel statistics — mean `(0.485, 0.456, 0.406)`, std `(0.229, 0.224, 0.225)`.
- Training augmentation: random resized crop, horizontal flip, color jitter.

**Training** (`model/train.py`, executed on Colab T4 GPU): stratified 80/20 train/validation split, label smoothing 0.1, cosine annealing LR schedule, mixed-precision (`torch.cuda.amp`), 10 epochs, best-checkpoint selection on validation accuracy. Final result: **train acc 99.96%, val acc 99.89%** (Table 6.2).

**Inference & post-processing** (`app/services/inference.py`):

1. Tensor `(1, 3, 224, 224)` → forward pass → logits `(1, 39)`.
2. `softmax(dim=1)` → probabilities verified to sum to 1.0.
3. Top-3 classes extracted with confidences scaled to percent.
4. `healthy_confidence` = summed probability mass of all classes flagged `is_healthy` in `disease_info.json`.
5. **Low-confidence rejection:** if top-1 < `MIN_CONFIDENCE` (0.60), or `Background_without_leaves` dominates, the response sets `low_confidence: true` with the warning *"The image may not contain a clear leaf — please retake the photo."*

**Disease metadata** (`data/disease_info.json`): all 39 classes carry `display_name`, `crop`, `description`, `prevention[]`, `recommended_supplement`, and `is_healthy` — returned inline with every prediction so the farmer receives actionable guidance, not merely a label.

## 5.2 Authentication & Backend Logic

**Password security.** `passlib` bcrypt with automatic salt; passwords are never stored or logged in plaintext. Minimum length enforced at the Pydantic schema layer (≥ 8 characters).

**Token security.** On login, a JWT (HS256, `JWT_SECRET` env var, 7-day expiry) encodes the user ID. `app/api/deps.py::get_current_user` decodes and validates the token on every protected request; `get_optional_user` permits anonymous scans.

**CRUD endpoints:**

| Method | Path | Auth | Purpose |
|---|---|---|---|
| POST | `/auth/signup` | No | Register farmer |
| POST | `/auth/login` | No | Issue JWT |
| GET | `/auth/me` | Yes | Current user profile |
| GET/POST | `/crops` | Yes | List / add crops |
| PATCH/DELETE | `/crops/{id}` | Yes | Update / delete own crop |
| GET | `/scans` | Yes | History; filters: `crop_id`, `healthy`, `disease`, `limit`, `offset` |
| GET | `/scans/{id}` | Yes | Single scan (owner only) |
| POST | `/predict` | Optional | Inference; persists scan if authed |

Crop ownership is enforced per-request: every crop/scan query is scoped by `user_id`, preventing horizontal privilege escalation (verified by tests). Cross-user access returns 404, not 403, to avoid leaking resource existence.

**Scan persistence.** On authenticated `/predict`, the image bytes are written via the storage abstraction (`app/services/storage.py`) to `uploads/<user_id>/<uuid>.<ext>` (local) or uploaded to Cloudinary (production), and a `ScanHistory` row records image URL, top-1 disease, confidence, health flag, treatment text, and timestamp.

**Database migrations.** Alembic manages schema versioning; the Docker entrypoint runs `alembic upgrade head` before starting Uvicorn, so schema drift cannot occur on deploy.

## 5.3 Frontend Implementation

React 18 + TypeScript SPA built with Vite (~150 KB bundle), styled with Tailwind CSS. Three routes:

- **`/` (Home)** — drag-and-drop upload zone with `capture="environment"` (mobile opens the rear camera directly), file-type/size validation, loading state, and — when authenticated — a crop-link dropdown so scans attach to inventory. Results route to the diagnosis view.
- **`/result`** — diagnosis header (display name + crop), uploaded-image preview, top-3 `ConfidenceBar` components, healthy-class confidence indicator, low-confidence warning banner, `TreatmentCard` (prevention steps + supplement), and a reset control.
- **`/auth` and `/dashboard`** — login/register toggle; dashboard renders crop cards (add/delete) and a filterable scan history (crop dropdown, healthy/diseaseous filter) with treatment previews and image thumbnails.

Session state is held in `localStorage` (JWT + user object) and restored on load; `api/client.ts` auto-attaches the `Authorization` header. All API payloads are typed end-to-end via TypeScript interfaces mirroring the Pydantic schemas.

## 5.4 Configuration & Deployment

All environment-dependent values are externalized: `DATABASE_URL` (SQLite default → PostgreSQL in production), `JWT_SECRET`, `IMAGE_STORAGE` (`local`/`cloudinary`), `CLOUDINARY_URL`, `CHECKPOINT_PATH`, `MIN_CONFIDENCE`, `MAX_UPLOAD_MB`. `.env.example` documents every variable.

The multi-stage Dockerfile (a) builds the React bundle on Node 20, (b) installs CPU-only PyTorch wheels via `--index-url https://download.pytorch.org/whl/cpu` (~200 MB vs. >2 GB CUDA), (c) copies weights and migrations, and (d) runs migrations + Uvicorn on `python:3.11-slim`. `render.yaml` provisions managed PostgreSQL and wires `DATABASE_URL` automatically.

---

# CHAPTER 6 — SOFTWARE TESTING & RESULTS

## 6.1 Test Strategy

Testing follows a four-layer pyramid: unit tests for tensor/preprocessing correctness, integration tests for API contracts and error handling, data-integrity tests for metadata completeness, and end-to-end known-sample accuracy checks against the trained checkpoint. 95 automated tests execute in ~40 s via `pytest tests/ --cov=app --cov=model`.

## 6.2 Formal Test Case Table (representative)

| Test ID | Scenario | Input | Expected | Actual | Status |
|---|---|---|---|---|---|
| TC-01 | Logit shape | Tensor `(1,3,224,224)` | `(1,39)` logits | `(1,39)` | Pass |
| TC-02 | Softmax normalization | Random logits | Σp = 1.0 ±1e-5; p ∈ [0,1] | Verified | Pass |
| TC-03 | RGBA upload decode | RGBA PNG bytes | 3-channel RGB tensor | `(3,224,224)` | Pass |
| TC-04 | Grayscale upload | L-mode PNG | 3-channel RGB tensor | `(3,224,224)` | Pass |
| TC-05 | Known sample (scab) | `Apple___Apple_scab` image | Top-1 = Apple Scab | Apple Scab @93.1% | Pass |
| TC-06 | Known sample (healthy) | `Tomato___healthy` | Top-1 = healthy class | Healthy @89.3% | Pass |
| TC-07 | Non-leaf rejection | `Background_without_leaves` | Top-1 = background + warning | Background @90.0%, warning shown | Pass |
| TC-08 | Valid JPG upload | Real leaf JPEG | 200 + full schema | 200, schema verified | Pass |
| TC-09 | Valid PNG upload | Real leaf PNG | 200 + full schema | 200, schema verified | Pass |
| TC-10 | Non-image file | `.txt` payload | 4xx, never 500 | 400/422 | Pass |
| TC-11 | Corrupted image | Truncated JPEG bytes | Graceful 4xx | 422/400 | Pass |
| TC-12 | Missing file field | Empty multipart | 422 | 422 | Pass |
| TC-13 | Oversized upload | >15 MB file | 413 | 413 | Pass |
| TC-14 | Low-confidence stub | Stubbed 31% result | `low_confidence: true` + warning | Verified | Pass |
| TC-15 | Signup | Valid payload | 201 + user, hashed pw | Verified | Pass |
| TC-16 | Duplicate email | Same email twice | 409/400 conflict | 400 | Pass |
| TC-17 | Weak password | <8 chars | 422 | 422 | Pass |
| TC-18 | Login wrong pw | Bad credentials | 401 | 401 | Pass |
| TC-19 | Crop CRUD owner | Owner add/list/delete | 200/201/204 | Verified | Pass |
| TC-20 | Cross-user access | User B reads User A's crop | 404 | 404 | Pass |
| TC-21 | Scan persistence | Authed predict + crop_id | ScanHistory row + image saved | Verified live | Pass |
| TC-22 | Scan history filters | `?healthy=false&crop_id=n` | Filtered subset | Verified | Pass |
| TC-23 | Metadata integrity | All 39 classes | No empty fields, valid flags | 39/39 verified | Pass |
| TC-24 | Class-set consistency | class_names ↔ folders ↔ JSON | Identical sets | 39 = 39 = 39 | Pass |
| TC-25 | Anonymous predict | No auth header | 200, no history row | Verified | Pass |

*Full suite: 95 tests, 0 failures. Coverage report generated via `pytest --cov-report=term-missing`.*

## 6.3 Model Performance

Training log (Colab T4, EfficientNet-B0, 10 epochs, batch 32, mixed precision):

| Epoch | Train Loss | Train Acc | Val Acc |
|---|---|---|---|
| 1 | 0.9145 | 0.9400 | 0.9913 |
| 3 | 0.7119 | 0.9928 | 0.9955 |
| 6 | 0.6907 | 0.9982 | 0.9982 |
| 9 | 0.6834 | 0.9994 | **0.9989** |
| 10 | 0.6825 | 0.9996 | 0.9988 |

**Best validation accuracy: 99.89%.** Checkpoint size ≈ 16.5 MB. Live inference sample (13-image manual batch across diseases, healthy classes, and background): **13/13 correct top-1**.

## 6.4 Performance & Cloud Optimization

| Metric | Value | Technique |
|---|---|---|
| Image size (Docker) | ~1.2 GB (CPU torch) | CPU-only wheel index; multi-stage build |
| Frontend bundle | ~150 KB JS | Vite production build, code splitting |
| Cold-start inference | ~2–4 s | Single checkpoint load at startup |
| Warm inference | ~1–3 s/image (CPU) | `torch.no_grad()`, eval mode |
| DB query latency | <10 ms typical | Indexed FKs, `scanned_at`, `email` |
| Upload limit | 15 MB | Rejects before decode; protects memory |

**Known limitation:** label smoothing (0.1) intentionally caps softmax confidence near ~90%, so displayed confidences are conservative rather than overconfident — a deliberate calibration choice, not a defect.

---

# CHAPTER 7 — CONCLUSION & FUTURE ENHANCEMENTS

## 7.1 Summary of Achievements

LeafGuard successfully modernizes a research-grade CNN prototype into a complete, deployable agricultural decision-support system:

1. A 39-class EfficientNet-B0 classifier achieving **99.89% validation accuracy**, with structured agronomic guidance for every class.
2. A production FastAPI service featuring input validation, softmax confidence scoring, and non-leaf rejection — addressing the principal weakness of bare prototype classifiers.
3. A farmer management layer — JWT/bcrypt authentication, normalized PostgreSQL schema (users, crops, scan history), and image persistence via a local/Cloudinary abstraction.
4. A responsive React dashboard enabling crop inventory tracking and longitudinal disease-history filtering.
5. A verified, containerized deployment path (multi-stage CPU-only Dockerfile, Alembic migrations, managed-DB blueprint) and a 95-test automated suite.

## 7.2 Limitations

- Trained exclusively on PlantVillage's near-laboratory imagery; field photos with complex backgrounds will exhibit degraded accuracy (partially mitigated by the low-confidence gate).
- Single-image inference only; no field-scale or multi-leaf analysis.
- English-only treatment metadata; no offline capability.
- Free-tier hosting imposes cold-start latency and ephemeral-database constraints on the SQLite dev configuration.

## 7.3 Future Enhancements

1. **Regional language support** — vernacular treatment cards (Tamil, Hindi, Telugu) to reach the target farmer demographic.
2. **Offline edge inference** — ONNX Runtime / TensorFlow Lite export for on-device Android inference, removing connectivity dependence.
3. **Outbreak alerts** — district-level aggregation of anonymized scan data to warn of localized disease spread.
4. **Field-robust training** — fine-tuning on field-captured imagery (e.g., PlantDoc, field datasets) with domain adaptation.
5. **Multi-label & severity grading** — co-infection detection and lesion-coverage estimation for treatment dosage.
6. **Advisory integration** — partnership with agricultural extension services for expert-in-the-loop review of low-confidence scans.

---

# REFERENCES

[1] K. P. Ferentinos, "Deep learning models for plant disease detection and diagnosis," *Computers and Electronics in Agriculture*, vol. 145, pp. 311–318, 2018.

[2] S. P. Mohanty, D. P. Hughes, and M. Salathé, "Using deep learning for image-based plant disease detection," *Frontiers in Plant Science*, vol. 7, art. 1419, 2016.

[3] M. Tan and Q. Le, "EfficientNet: Rethinking model scaling for convolutional neural networks," in *Proc. ICML*, 2019, pp. 6105–6114.

[4] D. P. Hughes and M. Salathé, "An open access repository of images on plant health to enable the development of mobile disease diagnostics," *arXiv:1511.08060*, 2015.

[5] H. Touvron et al., "Training data-efficient image transformers & distillation through attention," in *Proc. ICML*, 2021.

[6] S. L. Happy et al., "A deep learning-based fusion approach for the automated detection of diseases of crops and plants," *IEEE Access*, vol. 9, pp. 35042–35054, 2021.

[7] A. Kamilaris and F. X. Prenafeta-Boldú, "Deep learning in agriculture: A survey," *Computers and Electronics in Agriculture*, vol. 147, pp. 70–90, 2018.

[8] FastAPI Documentation, "FastAPI framework, high performance," https://fastapi.tiangolo.com, 2024.

[9] SQLAlchemy Project, "SQLAlchemy 2.0 documentation," https://docs.sqlalchemy.org, 2024.

[10] PyTorch Project, "PyTorch: An imperative style, high-performance deep learning library," https://pytorch.org, 2024.

[11] J. W. Bullock et al., "Deep learning for plant disease diagnosis," *Plant Phenomics*, vol. 2022, art. 9868192, 2022.

[12] Render Documentation, "Deploy for free — render.com/docs," 2024.

---

# APPENDICES

## Appendix A — Repository Structure

```
leafguard/
├── app/                  # FastAPI backend
│   ├── api/              # routes, auth, crops routers, deps, schemas
│   ├── core/             # security (JWT, bcrypt)
│   ├── db/               # models.py, session.py
│   ├── services/         # inference, storage, disease_info
│   └── main.py           # app factory, static mounts, startup
├── model/                # model.py, preprocess.py, train.py, evaluate.py, predict.py
├── data/                 # class_names.txt, disease_info.json, PlantVillage/
├── frontend/             # React + TS + Vite + Tailwind SPA
├── checkpoints/          # leafguard.pt (trained weights)
├── alembic/              # schema migrations
├── tests/                # 95-test pytest suite + test_images/
├── Dockerfile            # multi-stage production image
├── render.yaml           # Render blueprint
└── DEPLOY.md             # deployment guide
```

## Appendix B — API Endpoint Summary

| Endpoint | Method | Auth | Description |
|---|---|---|---|
| `/health` | GET | No | Service + model status |
| `/classes` | GET | No | 39-class taxonomy |
| `/predict` | POST | Optional | Leaf diagnosis (multipart image) |
| `/auth/signup` | POST | No | Farmer registration |
| `/auth/login` | POST | No | JWT issuance |
| `/auth/me` | GET | Yes | Profile |
| `/crops` | GET/POST | Yes | Crop inventory |
| `/crops/{id}` | PATCH/DELETE | Yes | Crop management |
| `/scans` | GET | Yes | History with filters |
| `/scans/{id}` | GET | Yes | Single scan |
| `/docs` | GET | No | Interactive OpenAPI UI |

## Appendix C — Training Hyperparameters

| Parameter | Value |
|---|---|
| Backbone | EfficientNet-B0 (ImageNet init) |
| Classes | 39 |
| Input size | 224 × 224 RGB |
| Optimizer | AdamW |
| LR schedule | Cosine annealing |
| Label smoothing | 0.1 |
| Epochs | 10 |
| Batch size | 32 |
| Mixed precision | Yes (FP16, T4 GPU) |
| Split | 80/20 stratified |
| Augmentation | Random crop, h-flip, color jitter |
| Best val accuracy | 99.89% |

---

*End of Report*
