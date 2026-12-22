# LeafGuard — Viva Defense Kit

> Project: **LeafGuard — Cloud-Based Plant Leaf Disease Detection & Crop Health Management System**
> Presented by: Gayathri R | Department of CSE (AI & ML) | 2026–2027

---

## 1. Three-Minute Executive Pitch

*(Speak at a measured pace — ~140 words per minute. Practice twice out loud.)*

> "Good morning, respected panel.
>
> Plant diseases destroy up to **40% of global crop yield every year**, and the first visible sign is always on the leaf. The problem is diagnosis: there is roughly **one plant pathologist for every thousand hectares** of farmland. A farmer in a village may lose an entire tomato crop before anyone can identify the blight.
>
> Existing open-source solutions — like the popular PyTorch Plant Disease Detection prototype — solve only *half* the problem. They return a class label and a confidence score. That's it. No treatment advice, no user accounts, no records, no way to deploy it for real farmers. It's a research demo, not a product.
>
> **LeafGuard** closes that gap. We modernized that prototype into a complete, cloud-hosted agricultural decision-support system with three layers.
>
> **First, the AI layer.** We fine-tuned an EfficientNet-B0 CNN on the PlantVillage dataset — 55,000 images, 39 disease and healthy classes — achieving **99.89% validation accuracy**. Inference runs through a FastAPI service with calibrated softmax scoring and a low-confidence rejection gate, so blurry or non-leaf photos get flagged instead of hallucinated diagnoses. Every prediction returns not just the disease name, but prevention steps and the recommended treatment.
>
> **Second, the application layer.** Farmers register with bcrypt-hashed passwords and JWT authentication, maintain a crop inventory — crop name, plot, planting date — and every scan is persisted to a normalized PostgreSQL database with the image, diagnosis, confidence, and timestamp.
>
> **Third, the deployment layer.** The entire stack — React frontend, FastAPI backend, ONNX-optimized inference — runs in a single Docker container on free-tier cloud infrastructure, serving farmers over HTTPS with zero installation.
>
> In short: **LeafGuard turns a GitHub prototype into a tool a farmer can actually use on their phone.** Thank you."

---

## 2. Slide-by-Slide Outline (10 Slides)

### Slide 1 — Title

**On screen:**
- LeafGuard logo/name
- "Cloud-Based Plant Leaf Disease Detection & Crop Health Management System"
- Gayathri R | CSE (AI & ML) | 2026–2027

**Speaker note:** One line only — "Today I'm presenting LeafGuard, a full-stack precision agriculture platform." Move on fast.

### Slide 2 — Problem Statement

**On screen:**
- 🌾 40% crop yield lost to diseases annually (FAO)
- 👨‍🌾 1 pathologist per ~1000 ha cultivated land
- 📵 Farmers identify disease *after* crop damage — too late for treatment
- ❌ Existing tools: label-only output, no guidance, no records, no deployment path

**Speaker note:** "The bottleneck isn't model accuracy — it's the gap between a lab prototype and a farmer's reality."

### Slide 3 — Existing vs. Proposed System

**On screen (two-column table):**

| Aspect | Open-source prototype | LeafGuard |
|---|---|---|
| Classes | 38 | 39 (+ background rejection) |
| Output | Label only | Label + treatment + prevention |
| Users | None | JWT auth, crop inventory |
| History | None | Persistent scan logs (Postgres) |
| Deploy | Notebook | Docker → public HTTPS URL |
| Confidence gate | None | Low-confidence/non-leaf rejection |

**Speaker note:** "We didn't just retrain a model — we engineered the system around it."

### Slide 4 — System Architecture

**On screen:** Architecture diagram (React SPA → FastAPI → Inference Engine → Postgres + Storage)

**Speaker note:** "Single-container deployment: React build served by FastAPI, ONNX Runtime inference, SQLAlchemy ORM over PostgreSQL, pluggable image storage. Everything externalized via environment variables — twelve-factor methodology."

### Slide 5 — ML Pipeline

**On screen:**
- EfficientNet-B0 backbone, ImageNet pretrained → 39-class head
- 224×224 RGB, ImageNet normalization
- Training: 55,448 images, 10 epochs, label smoothing 0.1, cosine LR, mixed precision (Colab T4)
- **Results: 99.89% val accuracy, 13/13 live sample batch correct**
- Low-confidence threshold (0.60) + dedicated `Background_without_leaves` class

**Speaker note:** "EfficientNet-B0 chosen deliberately — best accuracy per parameter for CPU inference. Confidence scores are intentionally conservative due to label smoothing — we prefer an honest 90% over a fake 99.9%."

### Slide 6 — Database Design

**On screen:** ER diagram + schema table

- `users` (id, full_name, email UK, hashed_password, phone, location)
- `farmer_crops` (id, user_id FK→CASCADE, crop_name, plot_name, planted_date)
- `scan_history` (id, user_id FK, crop_id FK nullable SET NULL, image_url, predicted_disease, confidence, is_healthy, treatment, scanned_at)

**Speaker note:** "Three normalized tables. `crop_id` is nullable with SET NULL — a scan survives crop deletion. All foreign keys and timestamps indexed for fast history queries. Ownership enforced per-request — users can only see their own data."

### Slide 7 — Security & API Design

**On screen:**
- bcrypt password hashing (adaptive salt)
- JWT (HS256, 7-day expiry), stateless auth
- Pydantic validation: password ≥8 chars, email format, 15MB upload cap
- 422/400/413/404 error taxonomy — cross-user access returns 404 not 403

**Speaker note:** "Stateless JWT means the backend scales horizontally without session stores. Every crop/scan query is scoped by user_id at the ORM level — no horizontal privilege escalation."

### Slide 8 — Testing & Results

**On screen:**
- **95 automated tests, 0 failures** (~40s suite)
- 4 layers: tensor shapes/softmax bounds, preprocessing (RGBA/gray→RGB), API edge cases (corrupt/oversized/missing files), metadata integrity (39/39 classes)
- Known-sample accuracy: 6/6 test images classified correctly
- Live demo: 13-image batch — diseases, healthy, and background all correct

**Speaker note:** "Tests aren't an afterthought — the suite caught real bugs during development, including the RGBA decode path and schema-validation issues."

### Slide 9 — Cloud Deployment

**On screen:**
- Multi-stage Dockerfile: Node build → python:3.11-slim
- **ONNX Runtime instead of PyTorch** → ~10× less RAM, fits free tier (512MB)
- Render: web service + managed PostgreSQL, blueprint via `render.yaml`
- Live URL: leafguard-c4g0.onrender.com — HTTPS, zero cost

**Speaker note:** "Key engineering decision: we exported EfficientNet-B0 to ONNX after PyTorch wouldn't fit Render's free 512MB. Verified ONNX predictions are bit-identical to PyTorch. This is the difference between a project that demos and one that deploys for free."

### Slide 10 — Conclusion & Future Scope

**On screen:**
- ✅ Achieved: 99.89% accuracy, full-stack farmer platform, live public deployment, 95-test suite
- 🔮 Future: vernacular language support (Tamil/Hindi), ONNX offline mobile inference, district-level outbreak alerts from aggregated scans, field-image fine-tuning (PlantDoc)

**Speaker note:** "LeafGuard proves that a student project can take an open-source ML prototype all the way to a deployed, tested, multi-user agricultural product — for zero infrastructure cost."

---

## 3. Live Demo Walkthrough Script

**Pre-demo checklist (do this 15 min before):**
- [ ] Open https://leafguard-c4g0.onrender.com — if cold, wait ~60s (free tier sleeps)
- [ ] Have 3–4 leaf photos ready in a folder: one diseased, one healthy, one obvious non-leaf (e.g., a photo of soil/your hand)
- [ ] Open `/docs` in a second tab to show the API schema if asked
- [ ] Close notification-heavy apps; test screen share beforehand

**Demo flow (~4 minutes):**

| # | Action | Say this |
|---|---|---|
| 1 | Show homepage | "This is what a farmer sees — no installation, just a browser. Drag and drop or use the phone camera." |
| 2 | **Anonymous scan** — upload diseased leaf | Point at top-3 predictions + confidence bars: "Softmax probabilities over all 39 classes. Notice confidence is ~90%, not 99.9% — deliberate calibration." |
| 3 | Scroll to treatment card | "This is what the prototype never gave you — prevention steps and recommended treatment, pulled from our 39-class metadata." |
| 4 | Upload a **non-leaf photo** (soil/hand) | "Watch the rejection gate — the background class wins and we show the 'no leaf detected' warning instead of a fake diagnosis." |
| 5 | Click **Login** → register a new farmer account (name, email, password, location) | "bcrypt hashing, JWT issued — stateless auth, no session store needed." |
| 6 | Go to **Dashboard** → add a crop (e.g., Tomato, North Field, today's date) | "Crop inventory — normalized table, foreign-keyed to the user." |
| 7 | Back to scan page → upload leaf again **with crop linked** | "Now the scan persists — image saved, row written to scan_history with confidence and treatment." |
| 8 | Return to Dashboard → show scan history + filters | "Every diagnosis is longitudinal — filter by crop or health status. This is the data a farmer actually needs across a season." |

**If something breaks live:**
- Cold start (>30s white screen) → "Free-tier cloud wakes on demand — this is the cold-start trade-off we documented." Refresh once.
- Upload slow → "CPU inference, ~2s per image on a free instance — ONNX Runtime keeps it lightweight."
- Never debug live — switch to slides and explain.

---

## 4. Top 15 Viva Questions & Model Answers

### Deep Learning

**Q1. Why EfficientNet-B0 and not a heavier model like ResNet-50 or ViT?**
> "EfficientNet-B0 gives the best accuracy-per-parameter ratio via compound scaling. At 5.3M parameters it reaches 99.89% on our task while staying fast enough for CPU inference on a 512MB free-tier instance. A ViT would be more accurate on paper but its quadratic attention cost makes CPU deployment impractical."

**Q2. What does the softmax output represent, and why do confidences cap around 90%?**
> "Softmax converts logits into a probability distribution summing to 1. Our confidences cluster near 90% because we trained with label smoothing of 0.1 — it prevents overconfident predictions and improves calibration. An honest 90% is more trustworthy than a misleading 99.9% on real-world photos."

**Q3. How do you handle overfitting on 55k images?**
> "Three mechanisms: stratified 80/20 split so every class is represented in validation; augmentation — random resized crop, horizontal/vertical flip, color jitter; and dropout in the classification head. The train/val gap stayed below 0.1%, confirming no meaningful overfitting."

**Q4. Your dataset is lab-controlled PlantVillage images — won't real field photos fail?**
> "Honest answer: yes, accuracy will drop on field imagery — that's a documented limitation. We mitigate it two ways: the `Background_without_leaves` class rejects non-leaf inputs, and the low-confidence threshold flags uncertain predictions for retaking rather than guessing. Future work includes fine-tuning on field datasets like PlantDoc."

**Q5. Why top-3 predictions instead of just top-1?**
> "Plant diseases are visually confusable — early blight vs. septoria vs. target spot on tomato are nearly identical to the untrained eye. Showing top-3 with probabilities lets the farmer see the differential diagnosis and makes the system's uncertainty transparent."

### Database Design

**Q6. Why these three tables? Is the schema normalized?**
> "Users, farmer_crops, scan_history map directly to the entities: a farmer grows crops and performs scans. It's in third normal form — no repeating groups, no transitive dependencies. `crop_name` lives on the crop, not duplicated per scan; treatment text lives on the scan as a snapshot so historical records don't change if metadata is updated."

**Q7. Why is `crop_id` nullable with ON DELETE SET NULL?**
> "A farmer can scan any leaf without pre-registering the crop — that's the anonymous-to-authenticated UX flow. If they later delete that crop, we keep the scan history but unlink it, rather than cascading-delete diagnostic records a farmer may need for agronomic advice."

**Q8. How do you prevent one farmer from reading another's scans?**
> "Every query is scoped by `user_id` at the ORM level — `db.scalars(select(ScanHistory).where(user_id == current_user.id))`. Cross-user access returns 404, not 403, so we don't even leak that the resource exists. There's a dedicated test proving User B gets 404 on User A's crop."

**Q9. Why index `scanned_at`, `email`, and all foreign keys?**
> "Composite access patterns: login does `WHERE email = ?` on every request; history does `WHERE user_id = ? ORDER BY scanned_at DESC`; crop lookups join on `crop_id`. Without indexes these become table scans — at 55k+ scans they'd degrade noticeably. We indexed exactly the columns in WHERE/JOIN/ORDER BY clauses."

### Web Security

**Q10. Why bcrypt and not SHA-256 for passwords?**
> "SHA-256 is fast — that's the problem. An attacker with the hash database can try billions of guesses per second. bcrypt is deliberately slow and memory-hard with adaptive cost, plus automatic per-password salting. passlib handles both. We never store or log plaintext."

**Q11. Explain your JWT design — expiry, secret, revocation?**
> "HS256-signed tokens, 7-day expiry, secret from environment variable — never hardcoded. It's stateless: no session table needed, which suits horizontal scaling. Trade-off we accept: no server-side revocation — a stolen token is valid until expiry. For a farmer app with low-risk data, that's acceptable; OAuth2 refresh-token rotation would be the upgrade path."

**Q12. How do you validate uploads?**
> "Four layers: FastAPI's multipart parser, a 15MB size cap rejected before decode, PIL decode with `.convert('RGB')` which uniformly handles JPEG/PNG/RGBA/grayscale, and content-based rejection — corrupted bytes return 4xx, never 500. There's a dedicated test asserting no 500 on garbage input."

### Cloud / DevOps

**Q13. Why ONNX Runtime instead of PyTorch in production?**
> "Memory. Render's free tier gives 512MB — PyTorch import alone uses ~500MB and the container OOM-crashed on deploy. ONNX Runtime runs the same EfficientNet-B0 weights in ~150–250MB total. I verified predictions are numerically identical to the PyTorch engine — it's the same model, different runtime."

**Q14. Your containers are stateless — what happens to uploaded images and the database on restart?**
> "Two different answers. The database is external — managed PostgreSQL survives redeploys. Images use a storage abstraction: local disk in dev, Cloudinary in production — the container never owns persistent state. On the free tier we accept ephemeral local storage; the architecture is already designed so flipping `IMAGE_STORAGE=cloudinary` makes images durable with zero code changes."

**Q15. How does the app behave when the model file is missing?**
> "Graceful degradation by design: the server still starts, `/health` reports `model_loaded: false`, and `/predict` returns a clean 503 with instructions — instead of a crash-loop. This separation of 'service up' from 'model ready' is deliberate for cloud health checks."

---

## Quick Reference Card

| Fact | Value |
|---|---|
| Dataset | PlantVillage, 55,448 images, 39 classes |
| Model | EfficientNet-B0, ImageNet-pretrained |
| Val accuracy | **99.89%** (10 epochs, Colab T4) |
| Inference | ONNX Runtime (prod) / PyTorch (dev), ~1–3s CPU |
| Tests | **95 passing**, 4-layer suite |
| Backend | FastAPI + SQLAlchemy 2.0 + Alembic |
| DB | PostgreSQL (Render) / SQLite (dev) |
| Auth | bcrypt + JWT (HS256, 7-day) |
| Frontend | React 18 + TS + Vite + Tailwind |
| Deploy | Docker multi-stage → Render free tier |
| Live URL | https://leafguard-c4g0.onrender.com |
| Repo | github.com/Gayathri21942/LeafGuard |

*Break a leg.* 🌱
