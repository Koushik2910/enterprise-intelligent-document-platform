# Project Learning Handbook

## Enterprise Intelligent Document Platform (EIDP)

### A Beginner-Friendly Guide to Machine Learning, Deep Learning, Computer Vision, NLP, and MLOps—Taught Through One Real Project

---

**Purpose of This Handbook**

This handbook is written to teach *you*—assuming no prior AI/ML background, but comfort with programming—everything about this project, from the business problem it solves down to every technology and concept used to build it. It is grounded entirely in this project's real history: real decisions, real bugs found and fixed, and real experimental results, not generic textbook examples.

**How to Use This Handbook**

Read it front to back for a full learning path, or use the Table of Contents and Glossary (Section 9) to jump directly to any topic. Each section ends with a "What Should I Remember?" summary for fast review. Section 8 provides one-page cheat sheets for quick revision, and Section 7 provides interview-ready questions and answers at three difficulty levels.

---
# Section 1: Project Overview

## Welcome

Before we touch a single line of code or a single technical term, let's talk about what you are actually building — in plain human language, the way you'd explain it to a friend at dinner.

You are building a system that looks at a document — a scanned invoice, a form, a letter, a resume, anything — and automatically figures out **what kind of document it is** and **pulls the important information out of it**, without a human having to read it first.

That's it. That's the whole idea. Everything else in this handbook is just "how do we actually make a computer do that."

---

## 1.1 What Problem Are We Solving?

### The Real-Life Analogy

Imagine you run a company, and every single day, hundreds of documents land on your desk: invoices from vendors, resumes from job applicants, insurance claims, contracts, forms. Right now, you have a team of people whose entire job is to:

1. Look at each document and figure out what it is ("Oh, this is an invoice")
2. Read through it and manually type the important details into a computer system (vendor name, amount, date)
3. Double-check everything is correct
4. File it away

This is slow. It's expensive — you're paying people to do repetitive reading and typing. It's error-prone — humans get tired and make typos. And it doesn't scale — if your company grows and starts receiving 10x more documents, you need 10x more people doing this.

**This project builds the "robot assistant" that does steps 1 and 2 automatically**, and only asks a human to step in when the robot isn't confident about something. That last part matters enormously, and we'll come back to it.

### The Technical Explanation

This category of software has a real industry name: **Intelligent Document Processing (IDP)**. It refers to any system that uses Artificial Intelligence (AI) to automatically read, classify, and extract structured data from unstructured documents (a "document" here can be a PDF, a scanned image, a photo of a paper document — anything that isn't already neatly organized data like a spreadsheet).

Our project is a specific kind of IDP system, specialized (at least to start) on **invoices and financial documents**, because that's a problem nearly every company has, and it has the richest set of publicly available data and research to learn from.

---

## 1.2 Why Do Companies Actually Pay For This?

Let's think like a business owner for a second, not an engineer.

| Reason | Plain-Language Explanation |
|---|---|
| **It saves money** | Every document a human types by hand costs real minutes of paid labor. Multiply that by thousands of documents a month, and the cost adds up fast. Automating even 70% of that work is a direct cost saving. |
| **It's faster** | Some business processes — like approving a loan, or paying a claim — are stuck waiting on someone to process a document. Faster document processing means faster business, which customers notice and appreciate. |
| **It's more consistent** | A tired human at 4pm on a Friday makes more mistakes than one at 9am on a Monday. A well-built AI system doesn't get tired, and its error patterns are much more predictable and fixable. |
| **It's auditable** | In industries like banking and insurance, regulators want to know *why* a decision was made. A good AI system can explain itself ("I extracted this amount because it appeared right next to the words 'Total Due'"), which is actually a selling point, not just a compliance checkbox. |

### An Important Design Choice: We Are NOT Trying to Remove Humans

A common mistake when building this kind of system is to try to make it 100% automatic — no human ever looks at anything. This project deliberately does **not** do that. Instead, it follows a pattern called **human-in-the-loop**.

**Analogy:** Think of airport security. Every bag goes through an X-ray scanner (the automated system). Most bags get a clean pass. But if the scanner sees something unusual or isn't sure, it flags the bag for a human to open and check by hand. The scanner doesn't try to be perfect on its own — it tries to be really good at knowing *when it's not sure*, and handing off exactly those cases to a human.

Our system works the same way: it processes a document, and if it's confident, it approves it automatically. If it's not confident, it puts the document in a queue for a human reviewer to check. This turns out to be one of the most important design decisions in the whole project, and you'll see it come up again and again.

---

## 1.3 What Does the Application Actually Do? (The Full Journey)

Let's walk through the *entire* journey of one single document, from the moment someone uploads it, to the moment the final structured data comes out the other side. This is the heart of understanding the whole project — everything else in this handbook is really just "here's how we build each step of this journey."

### The Journey, Step by Step

**Step 1 — Upload.**
A person (or another computer system) uploads a document — say, a scanned invoice photo. It could be a clean digital PDF, or it could be a slightly crooked, slightly blurry photo taken with a phone camera. Both need to work.

**Step 2 — Preprocessing (cleaning up the image).**
Before we even try to read the document, we clean it up using image-processing techniques — straightening it if it's tilted (this is called **deskewing**), removing visual noise, and adjusting brightness and contrast. Think of this like adjusting the focus and lighting on a photo before you try to read the text in it.

**Step 3 — Quality Check (is this even readable?).**
We check: is this image blurry? Is it too dark? Is it too small? If the image is so bad that no one — human or machine — could reliably read it, we don't even try. We flag it immediately for a human to look at (or ask for a better scan), instead of wasting time and giving a false answer.

**Step 4 — Classification (what kind of document is this?).**
Now we ask: is this an invoice? A letter? A resume? A form? This is a task called **classification** — sorting the document into one of several known categories. We use a Machine Learning model for this.

**Step 5 — Reading the Text (OCR).**
We run **Optical Character Recognition (OCR)** — technology that looks at the pixels of the image and figures out what words are actually written there, turning a picture of text into real, computer-readable text.

**Step 6 — Extraction (pulling out the important details).**
Now that we know it's an invoice and we can read the text, we pull out the specific fields that matter: vendor name, invoice number, date, total amount. This is harder than it sounds, because different invoices lay out this information completely differently.

**Step 7 — Confidence Scoring (how sure are we?).**
For every single piece of information we extracted, we calculate a confidence score — basically, "how sure is the system that this is correct?" This is what powers the human-in-the-loop safety net from Section 1.2.

**Step 8 — Routing.**
If everything looks confident and correct (say, above a certain confidence threshold, and the math checks out — line items actually add up to the total), the document is automatically approved. If not, it goes into a queue for a human to review and correct.

**Step 9 — Human Review (when needed).**
A human looks at the flagged fields, sees exactly why the system wasn't sure (this is called **explainability** — more on that later), corrects anything wrong, and approves it.

**Step 10 — Export.**
The final, correct, structured data (vendor, amount, date, etc.) is sent out to wherever it needs to go — an accounting system, a database, a report.

### The Full Flow Diagram

```
                    START: Document Upload
                            |
                            v
              +---------------------------+
              |   STEP 2: Preprocessing    |
              |  (straighten, clean, fix)  |
              +---------------------------+
                            |
                            v
              +---------------------------+
              |  STEP 3: Quality Check     |
              |  Is this even readable?    |
              +---------------------------+
                     |             |
              GOOD ENOUGH      TOO BAD
                     |             |
                     v             v
       +----------------------+   +--------------------+
       | STEP 4: Classify     |   | Flag for human /    |
       | (What kind of doc?)  |   | request re-scan     |
       +----------------------+   +--------------------+
                     |
                     v
       +----------------------+
       | STEP 5: OCR           |
       | (Read the text)       |
       +----------------------+
                     |
                     v
       +----------------------+
       | STEP 6: Extraction    |
       | (Pull out key fields) |
       +----------------------+
                     |
                     v
       +----------------------+
       | STEP 7: Confidence    |
       | Scoring                |
       +----------------------+
                     |
             +-------+-------+
             |               |
        CONFIDENT        NOT CONFIDENT
             |               |
             v               v
    +----------------+  +------------------+
    | STEP 8: Auto-   |  | STEP 9: Human    |
    | Approve         |  | Review Queue     |
    +----------------+  +------------------+
             |               |
             |               v
             |        Human corrects,
             |        approves
             |               |
             +-------+-------+
                     |
                     v
           +-------------------+
           | STEP 10: Export    |
           | structured data    |
           +-------------------+
                     |
                     v
                   DONE
```

Keep this diagram in your head as you read the rest of this handbook. Every technology we introduce — OpenCV, OCR engines, XGBoost, ResNet, confidence calibration — exists to make **one specific box in this diagram** work correctly. Nothing in this project exists for its own sake; everything has a clear job in this pipeline.

---

## 1.4 What Should I Remember From This Section?

- This project is an **Intelligent Document Processing (IDP)** system — it reads and understands documents automatically.
- It's specialized on **invoices and financial documents** to start, because they're common, valuable to automate, and have great public data available to learn from.
- The core design philosophy is **human-in-the-loop**: the system doesn't try to be perfect alone — it tries to know when it's unsure, and asks for help exactly then.
- The full journey of a document is: **Upload → Clean up → Quality check → Classify → Read text (OCR) → Extract fields → Score confidence → Auto-approve or send to human → Export.**
- Every technology in this project exists to make one step of that journey work. As you read on, keep asking yourself: "which step is this for?"
# Section 2: Application Architecture

## What Is "Architecture" Anyway?

**Analogy first.** Think about building a house. You don't just start stacking bricks randomly. You have a foundation, then walls, then plumbing and electrical wiring hidden inside the walls, then a roof, then interior finishing. Each layer has a specific job, and each layer depends on the layer below it being solid.

Software architecture is the same idea: it's the plan for how all the different pieces of the system fit together, in layers, where each layer has one clear job and passes its output to the next layer.

Our project has **10 layers**. We're going to walk through every single one. For each layer, I'll tell you: what it does, why it exists, what goes in, what comes out, what technology we use, and a simple real-world comparison.

---

## Layer 1: Ingestion

**Purpose:** Accept the uploaded file safely and get it ready for processing.

**Why it exists:** Before you can do anything with a document, you need a reliable "front door" — a place that accepts the file, checks it's actually a valid file (not corrupted, not a virus, not the wrong file type), gives it a unique ID, and stores it somewhere safe.

**Input:** A raw file (PDF, PNG, JPG, scanned image) from a user.

**Output:** A safely stored file with a unique ID, and a "job" queued up for processing.

**Technologies used:** FastAPI (for the upload endpoint), a storage system (local disk for now, designed to work with cloud storage like Amazon S3 later), and a job queue system.

**Real-world example:** This is like the reception desk at a doctor's office. You walk in, they check you in, give you a patient number, and put your file in the queue for the doctor to see you. The receptionist doesn't diagnose you — they just make sure you're safely logged into the system.

**Why not do it differently?** You might think: why not just process the document immediately when it's uploaded? The answer is **speed and reliability**. Processing a document (especially with OCR and AI models) can take several seconds. If we made the user's browser just sit there and wait, and something went wrong, we'd lose everything. By queuing the job, we can process it in the background, retry if something fails, and the user gets a "your document is being processed" response immediately instead of a frozen screen.

---

## Layer 2: Preprocessing (Computer Vision)

**Purpose:** Clean up the image before anything else touches it.

**Why it exists:** Real-world scanned documents are messy. They're crooked, they have shadows, they're grainy. If you fed a messy image straight into an AI model, it would perform much worse than if you first cleaned it up — just like it's easier to read a book under good lighting than in a dim room.

**Input:** The raw uploaded image.

**Output:** A cleaned-up image: straightened, resized to a manageable size, denoised (grain/speckle removed), and contrast-adjusted.

**Technologies used:** OpenCV — the standard, industry-wide toolkit for classical image processing.

**Real-world example:** This is like a photo editing app automatically straightening and brightening a photo before you post it — except here, we're doing it so a computer can read the text more reliably, not so it looks nice to a human.

**Why this approach is better than alternatives:** We could try to train a giant AI model to handle messy images directly without any cleanup. But that requires a lot more training data and compute, and it's much harder to understand *why* it fails when it does. Classical image processing (OpenCV) is fast, doesn't need training data, is well understood, and dramatically improves everything downstream — for a fraction of the cost.

---

## Layer 2.5: Document Quality Assessment (The Quality Gate)

**Purpose:** Decide whether this document is even worth processing further.

**Why it exists:** Imagine spending 10 seconds running expensive AI models on a photo that's so blurry no one could read it anyway. That's wasted computer time, and worse — the AI model might confidently give you a *wrong* answer instead of saying "I can't read this." This layer exists to catch bad-quality documents **before** they reach the expensive AI steps.

**Input:** The cleaned-up image from Layer 2.

**Output:** A quality score (0 to 100) and a pass/fail decision. If it fails, the document skips straight to human review instead of going through the AI pipeline.

**Technologies used:** OpenCV again, but used for measurement rather than fixing — checking things like blurriness (using a mathematical technique called Laplacian variance — don't worry, we'll explain that in the glossary), whether the image is too dark or too bright, and whether it's simply too small (too few pixels) to contain readable detail.

**Real-world example:** This is like a security guard checking IDs at a club entrance. The guard isn't deciding whether you're a good person — they're just checking "is this ID even valid and readable?" before you go any further.

**A real lesson from this exact project:** When we tested this layer against real documents, we found some genuinely surprising things. Documents were sometimes rotated by 30-45 degrees (much more than we expected), and our original "how bright is too bright" rule was actually wrong for this type of document — real documents were often brighter than we'd assumed, and the fix was to adjust our rule based on **real data**, not our first guess. This is a great example of a bigger lesson: **always check your assumptions against real data**, because your first guess is often wrong in ways you can't predict.

---

## Layer 3: OCR & Layout Extraction

**Purpose:** Turn the picture of text into actual, computer-readable text.

**Why it exists:** A computer looking at an image just sees a grid of colored dots (pixels). It has no idea those dots form the word "Invoice." OCR is the technology that bridges that gap — turning pixels into real text.

**Input:** The cleaned, quality-checked image.

**Output:** The actual text found in the document, along with information about *where* each word is located (this location information is called a **bounding box** — imagine drawing a small rectangle around each word).

**Technologies used:** Tesseract (an open-source OCR engine).

**Real-world example:** Think about how you learned to read as a child. At first, letters were just shapes. Eventually your brain learned to recognize those shapes as letters, and combinations of letters as words. OCR software does something conceptually similar — it's trained to recognize the shapes of letters and convert them into text.

**A real, important finding from this project:** We discovered something worth remembering: the OCR engine's own "confidence score" (how sure it says it is about each word) turned out to be **unreliable** — it didn't actually predict which documents were harder to read. This matters a lot: it means Layer 2.5 (the quality gate) is doing genuinely necessary work that the OCR engine's own confidence *can't* replace. Two systems checking quality from different angles is safer than trusting one system's self-reported confidence.

---

## Layer 4: Classification & Extraction

**Purpose:** Figure out what type of document this is, and pull out the specific important fields.

**Why it exists:** This is the "brain" of the whole system — the actual decision-making step.

**Input:** The image plus the OCR text and layout information.

**Output:** A predicted document category (e.g., "invoice") and a set of extracted fields (vendor name, date, total amount, etc.), each with a confidence score.

**Technologies used:** This layer has two competing approaches we're actively comparing (this comparison is one of the most important learning exercises of the whole project):
1. **Classical Machine Learning** (XGBoost) — using hand-designed measurements of the image (like how much of it is covered in ink, how many lines it has) as input.
2. **Deep Learning** (ResNet, a type of neural network) — looking directly at the raw image pixels and learning its own patterns, without us telling it what to measure.

**Real-world example:** Imagine two different detectives trying to identify a car's make and model. Detective A (classical ML) has a checklist: "measure the length of the car, count the doors, check the badge shape." Detective B (deep learning) just looks at thousands of photos of cars until they develop an intuition for what a BMW looks like versus a Toyota, without ever writing down an explicit checklist.

**Why compare both?** Because it's not obvious which one wins for a given problem and amount of data — and finding out through real testing (rather than assuming) is exactly what good engineering looks like. We'll cover the results of this exact comparison in the Sprint chapters.

---

## Layer 5: Validation & Business Rules

**Purpose:** Apply common-sense checks that no AI model inherently knows.

**Why it exists:** AI models are good at pattern recognition, but they don't automatically know business logic. For example: "the individual line items on an invoice should add up to the total." That's not a pattern-recognition problem — it's basic arithmetic, and it's much more reliable to just... check it directly with code, rather than hope an AI model has learned it.

**Input:** The extracted fields from Layer 4.

**Output:** Validation flags — does the math check out? Is this a duplicate of a document we've already seen?

**Technologies used:** Plain business-rule code, plus a technology called a **vector database** (ChromaDB) for detecting duplicate documents by comparing how similar they are to previously seen ones.

**Real-world example:** This is like a human accountant doing a final sanity check on a spreadsheet — not reading every number for meaning, just checking "do these add up correctly?"

---

## Layer 6: Confidence Scoring, Calibration & Explainability

**Purpose:** Decide how much to trust each answer, and be able to explain why.

**Why it exists:** This is the layer that makes the whole human-in-the-loop design (from Section 1) actually work. If our confidence scores are wrong, the entire safety net fails — we'd either bother humans with things that were actually fine, or worse, auto-approve things that were actually wrong.

**Input:** Raw prediction probabilities from the AI models.

**Output:** Calibrated (trustworthy) confidence scores, plus a human-readable explanation of *why* the model believes what it believes.

**Technologies used:** SHAP (for explaining classical ML decisions), and calibration techniques (we'll explain **Expected Calibration Error** and **Temperature Scaling** properly in Section 4 — they're important enough to deserve their own full explanation).

**Real-world example:** Imagine a weather forecaster who says "70% chance of rain" — if it actually rains about 70% of the time they say that, their confidence numbers are **calibrated** (trustworthy). If it only rains 40% of the time they say 70%, their confidence numbers are **miscalibrated** — even if their yes/no predictions are decent, their confidence numbers are lying to you. This layer makes sure our AI's confidence numbers behave like the good weather forecaster, not the bad one.

---

## Layer 7: Persistence

**Purpose:** Remember everything — permanently and safely.

**Why it exists:** Every document processed, every field extracted, every correction a human makes — this all needs to be stored so we can look back at it, generate reports, and prove (for compliance reasons) exactly what happened and when.

**Input:** All the data generated by every previous layer.

**Output:** Organized, queryable, permanent records.

**Technologies used:** A database (SQLite to start, with a design that can grow into PostgreSQL later) plus the vector database mentioned in Layer 5.

**Real-world example:** This is like a hospital's medical records system — every visit, every test result, every doctor's note gets permanently filed so it can be looked up later.

---

## Layer 8: API

**Purpose:** Provide a clean, well-defined way for the frontend (the visual app) and any other systems to talk to the backend (all the layers we just described).

**Why it exists:** The AI/processing logic (backend) and the visual screens (frontend) are built with completely different technologies. The API is the "translator" and "contract" between them — a clearly defined set of requests you can make ("give me the status of document #123") and responses you'll get back.

**Technologies used:** FastAPI — a modern Python framework specifically designed for building fast, well-documented APIs.

**Real-world example:** This is like a restaurant menu. You (the frontend) don't go into the kitchen (the backend) and cook your own food. You order from a fixed menu (the API), and the kitchen sends back exactly what you asked for.

---

## Layer 9: Frontend

**Purpose:** The actual visual screens a human interacts with.

**Why it exists:** All the AI intelligence in the world is useless if a human can't see it and interact with it. This layer is the upload screens, the review screens where a human checks flagged documents, the analytics dashboard, and so on.

**Technologies used:** Next.js and TypeScript — modern, widely-used tools for building web applications.

**Real-world example:** This is the dashboard of a car. The engine (backend) does the actual work, but you interact with the dashboard — the speedometer, the steering wheel — not the engine directly.

---

## Layer 10: MLOps / Observability

**Purpose:** Keep track of every experiment, every model version, and how well everything is performing over time.

**Why it exists:** Machine learning projects involve running many experiments — trying different models, different settings — and it's easy to lose track of what worked and why. This layer is the "lab notebook" of the whole project, done properly and automatically instead of relying on memory.

**Technologies used:** MLflow (for tracking experiments and model versions), Docker (for packaging the whole system so it runs identically everywhere), GitHub Actions (for automatically testing code changes).

**Real-world example:** Think of a scientist's lab notebook, where every experiment — what chemicals were used, what the result was, what temperature it was run at — gets written down carefully, so the experiment can be repeated or checked later. MLOps tools do this automatically for machine learning experiments.

---

## Putting It All Together: The Full Architecture Diagram

```
   [User]
     |
     v
+-----------------------------------------------------+
| Layer 1: Ingestion                                    |
| (Accept upload, store safely, queue for processing)   |
+-----------------------------------------------------+
     |
     v
+-----------------------------------------------------+
| Layer 2: Preprocessing (OpenCV)                        |
| (Straighten, clean, adjust image)                      |
+-----------------------------------------------------+
     |
     v
+-----------------------------------------------------+
| Layer 2.5: Document Quality Assessment                 |
| (Is this even readable? Pass or fail gate)              |
+-----------------------------------------------------+
     |
     v
+-----------------------------------------------------+
| Layer 3: OCR & Layout Extraction (Tesseract)            |
| (Turn pixels into text + word positions)                |
+-----------------------------------------------------+
     |
     v
+-----------------------------------------------------+
| Layer 4: Classification & Extraction (XGBoost/ResNet)  |
| (What type of doc? Pull out key fields)                 |
+-----------------------------------------------------+
     |
     v
+-----------------------------------------------------+
| Layer 5: Validation & Business Rules                    |
| (Does the math check out? Is it a duplicate?)            |
+-----------------------------------------------------+
     |
     v
+-----------------------------------------------------+
| Layer 6: Confidence, Calibration & Explainability        |
| (How sure are we, really? Why?)                          |
+-----------------------------------------------------+
     |
     v
+-----------------------------------------------------+
| Layer 7: Persistence (Database)                          |
| (Remember everything, permanently)                       |
+-----------------------------------------------------+
     |
     v
+-----------------------------------------------------+
| Layer 8: API (FastAPI)                                    |
| (The contract between frontend and backend)                |
+-----------------------------------------------------+
     |
     v
+-----------------------------------------------------+
| Layer 9: Frontend (Next.js)                                |
| (What the human actually sees and clicks)                  |
+-----------------------------------------------------+

   (Running alongside everything, all the time:)
+-----------------------------------------------------+
| Layer 10: MLOps / Observability (MLflow, Docker)           |
| (Track every experiment, package for reliable running)      |
+-----------------------------------------------------+
```

---

## What Should I Remember From This Section?

- The application is built in **10 layers**, each with exactly one clear job.
- Data flows through the layers in order: from raw upload, through cleaning and quality checking, through reading and understanding, through validation, and finally to storage and display.
- **Layer 2.5 (Quality Gate)** and **Layer 6 (Confidence & Calibration)** are the two layers that make the human-in-the-loop safety design from Section 1 actually work in practice.
- **Layer 4 (Classification)** is where the big "classical ML vs. deep learning" comparison happens — and we're finding out the answer through real experiments, not assumptions.
- Every technology choice (OpenCV, Tesseract, XGBoost, FastAPI, etc.) was picked because it's the right tool for that specific layer's job — not because it's trendy.
# Section 3: Complete Sprint Summary

## What Is a "Sprint"?

**Analogy first.** Imagine you're renovating a house, but instead of trying to do everything at once (which would be chaotic and overwhelming), you break the work into planned chunks: "This week, we design the floor plan. Next month, we do plumbing. After that, electrical." Each chunk has a clear goal, and you finish one chunk properly before starting the next.

A **sprint** is exactly this idea applied to building software. Instead of trying to build the entire AI document platform in one giant, chaotic effort, we break it into sprints — each with a specific goal, a specific set of things we're building, and a clear "done" state before moving on.

This section walks through every sprint of this actual project, in the order they really happened, including the mistakes we made and fixed along the way — because those mistakes are some of the best learning material in the whole handbook.

---

## Sprint 0: Product Design & Planning

### Goal

Before writing a single line of code, design the *entire product* properly: what problem it solves, who uses it, what the minimum working version looks like, and what the overall technical plan is.

### Why This Sprint Exists

**Analogy:** You wouldn't start building a house by randomly laying bricks. You'd first draw up blueprints — decide how many rooms, where the plumbing goes, what the budget is. Sprint 0 is the blueprint phase for this entire project. Skipping this step is one of the most common reasons software projects fail — people start coding before they actually know what they're building.

### What We Built

Not code — a **complete product design**, covering:
- The exact business problem (see Section 1)
- Who uses the product (three types of users: the person reviewing documents day-to-day, the manager watching overall performance, and the admin who configures the system)
- How this idea applies across different industries (banking, insurance, healthcare, and more)
- A precise "Minimum Viable Product" (MVP) — the smallest version of the product that's still genuinely useful, split into Must Have, Should Have, and Nice to Have features
- The full 10-layer architecture (Section 2 of this handbook)
- Which datasets to use, and importantly — chosen based on what the MVP actually needs, not chosen first and then designed around
- A full sprint roadmap — Sprint 1 through Sprint 11+, planned out in advance

### What Technologies Were Introduced

None yet — Sprint 0 is planning only, deliberately. Introducing technology choices before you know what you're building is a common beginner mistake.

### Why These Choices Were Made

One decision worth highlighting: the product was originally going to be called "InvoiceIQ," but during design review, it was renamed to **Enterprise Intelligent Document Platform (EIDP)** — a more general name — because the long-term vision is bigger than just invoices, even though invoices are where we're starting. This is a good lesson: name things based on where you're going, not just where you are today.

### How This Sprint Connects to the Next One

Sprint 0 produced the "rulebook" — a set of living documents that every future sprint would refer back to, update, and be judged against. Sprint 1 couldn't start until this rulebook existed.

### What Should I Remember From This Sprint?

- Good engineering starts with **planning**, not code.
- A real product design must answer: what problem, for whom, why would they pay, and what's the smallest version that's still useful?
- Naming and scoping decisions made early (like "EIDP" instead of "InvoiceIQ") shape everything that comes after — it's worth getting them right, even if it takes a little longer upfront.

---

## Sprint 1: Environment, Data, CV Preprocessing & Quality Gate

### Goal

Build the actual first working piece of the pipeline: get a development environment running, acquire a first (test) dataset, build the image cleanup pipeline (Layer 2), build the quality gate (Layer 2.5), and train the very first, simplest possible AI model as a baseline.

### Why This Sprint Exists

You have to start somewhere simple. Before trying anything fancy, you build the most basic working version of the pipeline, using **synthetic (fake, placeholder) data** — this is an important and deliberate choice, explained below.

### What We Built

- A properly organized code project (folders for configuration, data handling, image processing, quality checks, feature engineering, and model training)
- A **configuration system** — instead of hardcoding numbers everywhere in the code (like "resize images to 1600 pixels"), all such settings live in one readable settings file. This means you can change behavior without touching code.
- The Computer Vision preprocessing pipeline (Layer 2): straightening (deskewing), noise removal, contrast adjustment
- The Document Quality Assessment gate (Layer 2.5): blur detection, brightness/contrast checks, size checks
- A first, simple Machine Learning model (XGBoost) trained on hand-designed measurements of test images
- **MLflow** wired up to track this experiment properly

### What Technologies Were Introduced

- **Python** (the programming language for everything backend/ML)
- **OpenCV** (image processing)
- **XGBoost** (the first ML model)
- **MLflow** (experiment tracking)
- **Pydantic** (for the configuration system — it checks that settings are valid the moment they're loaded, catching mistakes early)

### Why We Used Synthetic Data First — An Important Lesson

Here's something genuinely worth understanding deeply, because it's a real engineering principle, not just a project detail: **Sprint 1 deliberately used fake, computer-generated placeholder images instead of real documents.**

**Why on earth would you do that?** Because Sprint 1's actual goal wasn't "get a good AI model" — it was "make sure the *pipeline* (all the code, wired together correctly) actually works, end to end, without errors." Using fake data for this is smart because:
1. It's instant — no need to wait for a huge real dataset to download
2. Any weird results are obviously not real ("wait, why is my model 97% accurate on fake data" is a red flag telling you something is *too easy*, not a success)
3. It completely separates two different kinds of problems: "does my code work?" versus "does my model perform well on real data?" — mixing these two questions together makes debugging much harder

This is a genuinely important lesson for any engineer: **validate your pipeline mechanics before you trust your results.**

### A Real Mistake We Made and Caught (Great Learning Material)

During a careful review of Sprint 1's code, we discovered something important: the Document Quality Assessment gate (Layer 2.5) had been built correctly, and it had tests proving the individual piece worked — but it was **never actually being called** by the real pipeline. It was like building a smoke detector, testing that the alarm sound works when you press the test button, but never actually installing it in the ceiling where it would detect real smoke.

**The lesson:** a piece of code passing its own tests does *not* prove it's actually wired into the system correctly. You have to test the *whole assembled machine*, not just its individual parts in isolation. This became a permanent rule for the rest of the project.

We also found a subtler bug: a "how much rotation did we apply to fix this image" measurement was being used as if it were "how tilted is this image *after* fixing it" — two genuinely different numbers that had been accidentally treated as the same thing. Both bugs were found and fixed before moving forward.

### How This Sprint Connects to the Next One

Sprint 1 proved the pipeline *mechanics* work. Sprint 2's whole job was to replace the placeholder fake data with **real data** and see what actually happens.

### What Should I Remember From This Sprint?

- Build and test your pipeline's plumbing with fake/simple data before trusting it with the real thing.
- A test passing for one piece of code doesn't prove that piece is actually being used correctly by the rest of the system — always verify the whole assembled pipeline, not just its parts.
- Configuration (settings) should live outside your code, in one clear place, not scattered through it.

---

## Sprint 2: Real-Data Validation + OCR Integration

### Goal

Replace all the placeholder fake data with **real documents**, see what actually happens to our assumptions when tested against reality, integrate OCR (actual text reading), and measure whether adding OCR-derived information improves our AI model's accuracy.

### Why This Sprint Exists

Sprint 1 proved the machine runs. Sprint 2 asks the much scarier question: **does it actually work on real data?** This is where a huge amount of genuine learning happened in this project.

### What We Built

- Downloaded and organized a real dataset: **RVL-CDIP**, a well-known public collection of 320,000 real scanned documents across 16 categories (letters, forms, invoices, memos, and more)
- Ran real **Exploratory Data Analysis (EDA)** — carefully looking at the real data's actual properties (how bright are these images really? how big? how balanced are the categories?) instead of guessing
- Discovered and fixed **two real miscalibrations** in our quality-gate rules that only showed up once we tested against real data (explained below)
- Integrated real OCR (Tesseract) and ran a proper, evidence-based benchmark to decide which OCR engine to use
- Added OCR-derived measurements (like "how many words did we find" and "how confident is the OCR engine") as new input features to our AI model, and measured whether this improved accuracy

### What Technologies Were Introduced

- **Hugging Face** tooling (for downloading the real dataset)
- **Tesseract** (the actual OCR engine)
- A proper OCR benchmarking framework, designed so a second OCR engine (PaddleOCR) could be added later without rewriting anything

### The Big Real-Data Surprise #1: Our Resolution Rule Was Measuring the Wrong Thing

Our original quality-gate rule tried to estimate a document's real-world scan resolution (like "300 dots per inch") using a formula based on pixel width. This seemed reasonable on paper. But when tested against real data, it failed almost everything — even clearly fine, readable documents.

**Why?** Because RVL-CDIP's images are all pre-resized to a maximum of 1000 pixels, regardless of the original document's real physical size. Our formula was accidentally measuring an artifact of how the dataset was prepared, not real image quality at all. Once we understood this, we replaced the whole approach with something simpler and more honest: just check the raw pixel size directly, with a threshold based on what real images in this dataset actually look like.

**The lesson:** a formula that sounds scientifically reasonable can still be measuring the wrong thing entirely for your actual data. Always check against real examples, not just against your own reasoning.

### The Big Real-Data Surprise #2: Brightness Assumptions Were Wrong

Our brightness rule assumed documents shouldn't be brighter than a certain value. Real documents (mostly white background with black text) turned out to be brighter, on average, than we'd guessed. We adjusted the rule based on the real measured data.

### The OCR Benchmark: A Real, Evidence-Based Engineering Decision

Rather than just picking an OCR engine because it's popular, we built a proper benchmark: took 400 real images (a mix of easy and genuinely hard-to-read ones), ran Tesseract against all of them, and measured real results.

**A genuinely interesting finding:** Tesseract's own self-reported confidence score barely changed between easy and hard documents (63.4 vs 64.5 out of 100) — even though it was clearly extracting much less text from the hard ones (84.9 words on average versus 205.6). This tells us something important: **Tesseract's confidence score is not a trustworthy signal of real document difficulty.** This directly validates why our separate, independent quality gate (Layer 2.5) matters — we can't just trust the OCR engine's own opinion of itself.

We also tried to add a second OCR engine, PaddleOCR, for a fair comparison — but its required software (`paddlepaddle`) simply wasn't available for the exact version of Python being used on the development machine. Rather than spend excessive time fighting this, we made a deliberate, documented decision to proceed with Tesseract alone, and left PaddleOCR ready to add later if the situation changes. **This is a completely normal, healthy engineering decision** — sometimes the right call is "not now, but the door is left open," not "force it to work no matter the cost."

### Did Adding OCR Features Actually Help?

Yes — significantly. We took the exact same 1,600 real images used in our first real-data experiment, added three new OCR-based measurements (word count, average confidence, text density), and re-trained the model, changing nothing else. Accuracy jumped from **32.5% to 45.4%** — a real, meaningful improvement, confirmed because we deliberately kept everything else exactly the same, so we knew the OCR features were the actual cause.

### How This Sprint Connects to the Next One

Sprint 2 gave us a solid, real-data-tested classical Machine Learning result (45.4% accuracy) to serve as the benchmark that Sprint 3's deep learning approach would have to beat.

### What Should I Remember From This Sprint?

- Real data will surprise you. Always test your assumptions against it — don't trust formulas or rules that "seem reasonable" until you've checked them against reality.
- A benchmark should be evidence-based, not reputation-based — measure things yourself rather than assuming "everyone says X is better."
- A metric being unreliable for one purpose (Tesseract's confidence being a bad quality signal) doesn't mean it's useless for another purpose (it still helped as a model input feature). These are different questions.
- Sometimes the right engineering decision is to defer something (like PaddleOCR) rather than force it, as long as you document why and leave the door open.
# Section 3 (continued): Sprints 3 and Beyond

## Sprint 3: Deep Learning Classifier & Rigorous Model Comparison

### Goal

Build a **deep learning** model — specifically, fine-tune a pretrained ResNet-18 neural network — and rigorously compare it against Sprint 2's classical Machine Learning result (45.4% accuracy) to find out, with real evidence, whether deep learning is actually worth its extra complexity for this problem.

### Status: COMPLETE, with real results

### Why This Sprint Exists

Throughout Sections 1 and 2, we kept promising a real comparison between classical Machine Learning (hand-designed measurements + XGBoost) and Deep Learning (a neural network that learns its own patterns directly from pixels). Sprint 3 is where that promise gets tested for real, with real numbers.

### What We Built

- A **ResNet-18** fine-tuning pipeline, using a version of the model **pre-trained on ImageNet** (a giant, famous dataset of 1.4 million general photos) — more on why this matters in the Transfer Learning explanation in Section 4
- A deliberately **larger real-data sample** than Sprints 1-2 (6,400 images instead of 1,600) — because deep learning models generally need more examples to show their strength compared to classical ML, and we wanted a fair test
- Careful **hardware-aware engineering**: the development machine has no dedicated NVIDIA graphics card suitable for the fastest kind of AI training (called GPU acceleration), confirmed directly rather than assumed, so training happened on the CPU instead — slower, but the code was specifically designed to measure real timing early and warn before committing to a run that would take too long
- A frozen-backbone strategy by default: rather than retraining the *entire* neural network (which would be very slow on a CPU), we kept most of the pretrained network exactly as-is and only trained the final decision-making layer (just 8,208 of the model's 11.2 million total numbers) — a legitimate, standard technique when compute power is limited

### What Technologies Were Introduced

- **PyTorch** (the deep learning framework used to build and train the neural network)
- **torchvision** (provides the pretrained ResNet-18 model and image-handling tools)
- **ResNet-18** (the specific neural network architecture)
- **Transfer Learning** and **Fine-Tuning** (the technique of starting from a model that already knows general visual patterns, rather than starting from nothing)

### Why ResNet-18 (and Not Something Else)?

We considered three options:
1. **ResNet-18** — the one we chose. A lighter, faster version of the well-established ResNet family of neural networks.
2. **A Vision Transformer (ViT)** — a newer type of architecture that can be very powerful, but usually needs much *more* training data to show its advantage. Given our data size, a ResNet was the safer, more defensible choice.
3. **LayoutLM** — a document-specific model that understands text and layout together. This is genuinely exciting technology, but it's intentionally saved for a **later** sprint (Sprint 4, field extraction) where it fits better, rather than being pulled in early.

### Why CPU Training Instead of GPU?

This is worth understanding as a real, honest engineering constraint, not a technical failure. The development machine has an Intel Arc graphics chip, not an NVIDIA one — confirmed directly by running `nvidia-smi` (not found) and checking the video controller hardware, rather than assumed. The most common, well-supported way to accelerate deep learning training (something called CUDA) only works with NVIDIA graphics cards. Rather than chase a fragile, poorly-supported alternative path (which had already caused real problems earlier in the project with a different tool, PaddleOCR), the honest, pragmatic choice was: train on CPU, and be smart about keeping the training small and fast enough to be practical (smaller images, frozen backbone, fewer training passes).

### The Real Results

Training completed in about 6.5 minutes for 5 full passes over 6,400 images — comfortably inside the safety time budget the script was designed to enforce, and actually faster than the very first epoch's own early projection.

| Metric | Sprint 2's Classical Baseline (Experiment 3) | Sprint 3's ResNet-18 (Experiment 4) |
|---|---|---|
| Accuracy | 45.4% | **49.7%** |
| F1 Score (macro) | 0.446 | **0.490** |
| ROC-AUC | not computed | 0.895 |
| Training time | 3.84 seconds | 388 seconds (~100x slower) |
| Inference time (per document) | 0.056 ms | 17.73 ms (~315x slower) |

**Deep learning won on accuracy** — a real, meaningful +4.3 percentage point improvement, achieved with just 5 training passes and a frozen backbone. This is transfer learning doing exactly what it's supposed to do: the model's general visual knowledge from ImageNet transferred usefully to a completely different task (telling document types apart) with very little task-specific training.

**But the cost is real too**, and deliberately not glossed over: roughly 100 times slower to train and roughly 315 times slower per prediction. For context, remember Sprint 2's finding that OCR itself takes about 560 milliseconds per document — so ResNet-18's 17.73 milliseconds is still small next to OCR cost, but it's no longer *negligible* the way the classical model's 0.056 milliseconds was. This changes the shape of a real latency conversation.

### An Important Lesson: "Best" Doesn't Have to Mean One Thing

Rather than declare a single "winner" and move on, this project deliberately kept **both** results as valid, depending on what a real deployment actually needs:
- If **accuracy matters most** (say, a slow, careful review process where getting the classification right matters more than speed) → ResNet-18 is the better choice.
- If **speed and low compute cost matter most** (say, processing thousands of documents per second on limited hardware) → the classical XGBoost model remains the better choice.

This is a genuinely mature engineering habit: not every comparison needs to end in one universal answer. Sometimes the honest answer is "it depends on your constraints," and saying so clearly is better than forcing a false simplicity.

### What Should I Remember From This Sprint?

- A fair comparison between two approaches (classical ML vs deep learning) requires controlling your variables carefully — using more data for the deep learning test isn't "cheating," it's giving each approach a genuinely fair chance to show its real strength.
- **Transfer learning** (starting from a model pretrained on millions of general images) is what makes deep learning practical even with a relatively small, specific dataset like ours — real proof: a meaningful accuracy win from just 5 epochs of training only the final layer.
- Real hardware constraints (no powerful GPU) are a completely normal part of real-world engineering — the skill isn't having unlimited resources, it's making smart, honest decisions within the resources you actually have, and measuring rather than guessing.
- "Which model is best" can honestly be "it depends on your deployment priorities" — accuracy and efficiency are different axes, and collapsing them into one ranking can hide the real trade-off a business needs to understand.

---

## Sprint 4: Layout-Aware Field Extraction

### Goal

Move beyond just "what type of document is this" (classification) to actually pulling out the specific important fields from a receipt — the business name, the date, the address, and the total amount — using real ground-truth-labeled data (SROIE, a public dataset built specifically for this task).

### Status: IN PROGRESS

The rule-based baseline (described below) is complete, with real results. The next step — a more advanced, layout-aware model called LayoutLM — has not started yet.

### Why This Sprint Exists

Classification (Sprints 1-3) tells you *what* a document is. Extraction tells you *what it actually says*. This is the step that turns "this is a receipt" into genuinely useful structured data a business system could use directly.

### An Honest Correction Before We Start

The original plan for this sprint (written back in Sprint 0, before any real data had been examined) targeted four fields: vendor, invoice number, date, and total. Once we actually acquired the real SROIE dataset and looked at its true labels, we discovered SROIE simply doesn't have an "invoice number" field at all — its real, actual ground-truth fields are **company (vendor), date, address, and total**. Rather than quietly work around this or invent a workaround, the field list was honestly corrected to match real, available ground truth: **vendor, date, address, total**. This is a small but genuinely important habit: plans made before looking at real data are working hypotheses, not commitments, and should be corrected the moment reality disagrees with them — not defended.

### What We Built: The Rule-Based Baseline

Following the same discipline as Sprint 3 (classical approach first, fancier approach second, real comparison), we built a **rule-based** extraction system before touching any learned model:

- **Total:** search for currency-like numbers near the word "total" (or similar keywords), preferring the largest matching value — since receipts often print a subtotal, a tax amount, and a total together, and the true total is usually the largest and/or last of these.
- **Date:** match against a set of common date patterns (SROIE receipts are from Malaysia, so day/month/year formats are common).
- **Vendor:** approximate as the first substantial line of text at the top of the receipt — the weakest of the four heuristics, since a business name has no strong keyword or format signal to anchor on the way a date or a total does.
- **Address:** find lines containing address-like keywords (street names, area names, state names) — also a comparatively weak heuristic.

### The Real Results

| Field | Accuracy | Why |
|---|---|---|
| **Date** | 64.3% | Strong anchor: a clear, recognizable pattern (day/month/year) |
| **Total** | 28.3% | Medium anchor: a keyword plus a number pattern, but multiple candidate numbers on a receipt can confuse it |
| **Vendor** | 11.9% | Weak anchor: no keyword or format signal at all |
| **Address** | 1.4% | Weakest reliable result — see the debugging story below for why this number is more complicated than it looks |

This result matches exactly what was predicted *before* running the experiment: fields with a strong, recognizable pattern (date) or reasonable keyword anchor (total) score far higher than fields with no strong anchor at all (vendor, address). That's not a coincidence — it's the heuristics working exactly as their own limitations predicted, and it sets up a genuinely meaningful test for LayoutLM: **its biggest opportunity to prove its value is on vendor and address**, the two fields where simple rules structurally cannot do much better.

---

### A Real Debugging Case Study: When Zero Percent Means "Bug," Not "Just Bad"

This is one of the most valuable stories in this whole project, and it deserves its own full walkthrough, because it teaches a debugging habit that applies far beyond this one project.

**What happened:** the very first run of the address extractor came back with an accuracy of exactly **0.0%** — not low, but *zero*, across all 361 real test receipts.

**Why zero is different from "just low":** a weak heuristic should still get lucky sometimes. If address extraction were merely imprecise, we'd expect some small, non-zero percentage — maybe 5%, maybe 10% — from pure chance matches. An exact zero across hundreds of real, varied documents is a mathematical red flag. It suggests something is *structurally* preventing any match from ever succeeding, not just making matches unlikely.

**The critical decision point:** at this moment, it would have been easy to jump straight to a fix — "the keyword list must be incomplete, let me add more keywords" or "OCR must be failing on addresses, let me look at the OCR settings." Both of those would have been *guesses*. Instead, the right first move — and the one actually taken here — was to **look at real evidence before forming any theory**: pull up actual predicted-address-versus-real-address pairs, side by side, and read them.

**What the evidence showed:** the predicted addresses were not garbage. They were genuinely correct *fragments* of the real address — for example, predicting `"NO 2 & 4, JALAN BAYU 4,"` when the true, complete address was `"NO 2 & 4, JALAN BAYU 4, BANDAR SERI ALAM, 81750 MASAI, JOHOR."` The found text was accurate; it just stopped too early.

**This one piece of evidence ruled out several wrong theories immediately:**
- *Not* an OCR quality problem — the text that was found was accurate.
- *Not* a dataset labeling problem — the ground truth addresses were reasonable, real addresses.
- *Not* a scoring/comparison bug — the comparison logic was correctly identifying that a short fragment doesn't equal the full address.

**The real root cause:** the address-extraction code only ever returned a single line of text. But real addresses on these receipts are almost always written across *multiple* lines — a street line, then a separate line for the area and postcode. A single-line prediction could **never** exactly match a multi-line true address, no matter how accurate that one line was. This made 0.0% not just likely, but mathematically guaranteed — the bug wasn't "the heuristic is weak," it was "the heuristic structurally cannot succeed even once."

**The fix:** teach the extractor to gather *multiple* consecutive lines that all look like they belong to the same address, stopping when it hits a clear signal that it's left the address section (like the words "GST," "Total," or a phone number appearing).

**Two more real bugs, caught before the fix even shipped:** while testing the fix itself (not after — *during* the process of verifying the fix worked), two further problems turned up: the line-gathering was initially too eager and swallowed an unrelated date line into the address by mistake, and joining multiple lines together produced doubled commas (like `"BAYU 4,, BANDAR"`). Both were caught by testing the fix against realistic examples before trusting it, and both were fixed immediately.

**The result after fixing:** address accuracy moved from **0.0% to 1.4%** — a genuine, real fix (the impossible is now merely difficult), but still a low absolute number, and that's worth explaining honestly rather than oversold. Matching a *whole, multi-line* address exactly is a much harder bar than matching a single value like a total or a date — any single OCR misreading anywhere across those 2-4 gathered lines fails the entire comparison. One confirmed real example: the ground truth read `"...B1750..."` while the actual OCR read `"...81750..."` — almost certainly either an OCR misread or, since `B1750` isn't even a valid postcode format, an error in the dataset's own original labeling — not a flaw in the extraction logic at all.

### The Lesson to Carry Forward

**A suspiciously extreme result (an exact 0%, or an exact 100%, or any number that looks "too clean") is itself a piece of evidence.** It's a signal to go look at real, specific examples before guessing at a cause — not a green light to immediately start changing code and hoping something helps. This exact discipline — inspect real data first, form a theory only after looking, verify the fix against real examples before trusting it — is the same habit that caught Sprint 1's quality-gate wiring bug and Sprint 2's real-data threshold miscalibrations. It's arguably the single most transferable skill in this entire project, more valuable long-term than any specific library or algorithm.

### What Should I Remember From This Sprint?

- Plans made before seeing real data are hypotheses, not commitments — correct them honestly the moment reality disagrees, as we did when SROIE turned out to have no invoice-number field.
- Field-extraction accuracy tracks directly with how strong an anchor pattern each field has — a keyword-and-format-anchored field (date) will outperform an anchor-free field (vendor) almost by design, and that's a predictable, explainable pattern, not a mystery.
- An exact 0% (or any suspiciously extreme metric) is a signal to inspect real evidence before hypothesizing a cause — guessing at a fix without that evidence risks fixing the wrong thing entirely.
- A fix being *correct* and a fix's resulting number being *large* are two different things — this fix was genuinely correct (it resolved a real structural bug) even though the resulting accuracy is still low, for entirely separate, explainable reasons (strict multi-line matching against noisy real-world OCR).
- Test your own fix against realistic examples before trusting it — two additional real bugs were caught this way, before ever reaching real data.

---

## Sprint 5: Confidence Calibration, Explainability & Validation (Planned)

### Goal

Make our confidence scores genuinely trustworthy (calibrated), and make our AI's decisions explainable to a human.

### Why This Sprint Will Exist

This directly builds the safety mechanism described all the way back in Section 1 — the human-in-the-loop design only works if our confidence numbers can actually be trusted.

### What We Will Build

- **Calibration curves** and a metric called **Expected Calibration Error (ECE)** to measure how trustworthy our confidence scores really are
- **Temperature Scaling** — a simple, standard fix for making a model's confidence scores more honest
- **SHAP** explanations for our classical ML model, so a human reviewer can see *why* the model made a particular decision
- Business rule validation (does the math add up? is this a duplicate document?)

### Expected Interview Value

This sprint produces some of the strongest interview material in the whole project, because calibration is a genuinely advanced, often-overlooked topic that shows real depth of understanding beyond just "my model got X% accuracy."

---

## Sprints 6 Through 11+: The Rest of the Journey (Planned, Brief Summary)

| Sprint | What It Builds | Why It Matters |
|---|---|---|
| **Sprint 6** | Backend API (FastAPI) + database | Makes the whole pipeline usable by a real application, not just scripts |
| **Sprint 7** | Frontend screens (Next.js) | The first complete, usable end-to-end product — upload a document and see results |
| **Sprint 8** | MLOps hardening (Docker, GitHub Actions) | Makes the whole system reliably reproducible and testable automatically |
| **Sprint 9** | Analytics dashboard + line-item extraction | Adds business-level reporting and handles more complex documents (tables) |
| **Sprint 10** | Deployment + monitoring | Makes the system actually live and watched for problems, not just running on a laptop |
| **Sprint 11+** | (Stretch) LLM-powered document Q&A | An optional advanced feature: ask natural-language questions about a document |

Section 6 of this handbook covers the future roadmap in more detail.

---

## What Should I Remember From This Whole Section?

- Every sprint builds on the one before it — you cannot skip steps and expect a good result.
- Real learning in this project often came from things going *wrong first* — a bug, a wrong assumption, a missing dependency — and figuring out why, not just from things going right.
- The project deliberately delays certain technologies (like LayoutLM) until the sprint where they actually fit, rather than using them just because they're impressive.
- Good engineering constantly asks: "is this actually true?" and checks against real evidence, rather than assuming.
# Section 4: Technology Explainer

This section explains every major technology used in this project, one at a time, in plain language. For each one, you'll get: what the letters stand for (if it's an abbreviation), a simple definition, a real-life comparison, why we actually need it, where exactly we use it in this project, what the alternatives were, and a short "if an interviewer asks about this" explanation you could actually say out loud.

---

## Python

**Full Form:** Not an abbreviation — named after the comedy group Monty Python.

**Definition:** A programming language known for being readable and relatively easy to learn, while still being powerful enough for serious engineering and AI work.

**Real-World Analogy:** If building software is like writing instructions for a very literal-minded assistant, Python is like writing those instructions in clear, everyday English rather than a dense, technical shorthand. Other languages can do the same jobs, but often need more words and stricter formatting to say the same thing.

**Why We Need It:** Nearly every major AI and Machine Learning tool (PyTorch, scikit-learn, OpenCV bindings, XGBoost) is built with Python as its primary interface. It's the de facto standard language for this kind of work.

**Where We Use It:** Everywhere in the backend and ML code — literally every file described in this handbook.

**Alternatives:** R (popular in statistics), Java, C++ (used for the actual internals of many AI libraries for speed, but rarely written directly by ML engineers day-to-day).

**Interview Explanation:** "I used Python because it's the industry standard for ML tooling — the ecosystem (PyTorch, scikit-learn, pandas) is unmatched, and its readability makes collaboration and code review faster."

---

## JSON

**Full Form:** JavaScript Object Notation.

**Definition:** A simple, text-based format for representing structured data — things like "a document has a vendor name, a total amount, and a date" — in a way that both humans and computers can easily read.

**Real-World Analogy:** Think of JSON like a neatly filled-out form with labeled fields: `Name: John`, `Age: 30`. It's just a standard, universally understood way to organize that information as text.

**Why We Need It:** It's the standard way our API sends and receives data (Layer 8 of the architecture).

**Where We Use It:** Every request and response through our FastAPI backend.

**Alternatives:** XML (older, more verbose), YAML (see below — more human-friendly for config files specifically).

**Interview Explanation:** "JSON is our API's data format — lightweight, human-readable, and natively supported by virtually every programming language and web browser."

---

## YAML

**Full Form:** "YAML Ain't Markup Language" (a slightly playful, self-referential name).

**Definition:** A human-friendly text format, commonly used for configuration files — settings that control how a program behaves, without needing to touch the actual code.

**Real-World Analogy:** If JSON is a neatly filled-out digital form, YAML is like writing the same information as a clean, indented outline — easier for a human to read and edit by hand, though it means the same thing to a computer.

**Why We Need It:** Sprint 1 introduced a configuration system so settings (like image resize dimensions or quality thresholds) live in one readable file instead of scattered through code.

**Where We Use It:** `base.yaml` — the master settings file for the whole ML pipeline.

**Alternatives:** JSON (less friendly for hand-editing), `.env` files (simpler, but less structured for nested settings).

**Interview Explanation:** "We use YAML for configuration because it's human-editable and supports nested structure cleanly, which matters when you have dozens of related settings grouped by category."

---

## API

**Full Form:** Application Programming Interface.

**Definition:** A defined set of rules for how two pieces of software can talk to each other — what requests you can make, and what responses you'll get back.

**Real-World Analogy:** A restaurant menu. You don't need to know how the kitchen actually cooks the food — you just need to know what you're allowed to order, and what you'll receive.

**Why We Need It:** It's Layer 8 of our architecture — the contract between the frontend (what a person sees) and the backend (where the actual processing happens).

**Where We Use It:** Every interaction between the Next.js frontend and the FastAPI backend goes through defined API endpoints (like "upload a document" or "get the status of document #123").

**Alternatives:** Different API styles exist (REST, which we use, versus GraphQL, versus gRPC) — REST is the most common and straightforward choice for this kind of application.

**Interview Explanation:** "Our API is a REST API built with FastAPI — it defines clear, versioned contracts between the frontend and the ML/processing backend, so each side can be developed and tested independently."

---

## FastAPI

**Definition:** A modern Python framework specifically designed for building fast, well-documented web APIs.

**Real-World Analogy:** If building an API from scratch is like building a whole restaurant kitchen yourself, FastAPI is like a professional commercial kitchen that already has the stoves, sinks, and layout ready — you just bring the recipes (your actual business logic).

**Why We Need It:** It's fast, it automatically generates interactive documentation for your API (so anyone can see exactly what requests are available), and it works very well with Pydantic (see below) for catching data mistakes early.

**Where We Use It:** Layer 8 of our architecture (planned for Sprint 6).

**Alternatives:** Flask and Django (older, very popular Python web frameworks, but not built from the ground up around modern speed and automatic validation the way FastAPI is).

**Interview Explanation:** "I chose FastAPI because it's fast, has built-in request/response validation via Pydantic, and auto-generates API documentation — which meaningfully speeds up both development and onboarding."

---

## Next.js and TypeScript

**Definition:** Next.js is a popular framework for building web application frontends (what a user actually sees and clicks on) using React. TypeScript is a version of the JavaScript programming language that adds strict "type checking" — catching a whole category of bugs before the code even runs.

**Real-World Analogy:** If JavaScript is like writing without ever checking your spelling, TypeScript is like writing with spell-check turned on — it catches mistakes (like accidentally trying to add a number to a piece of text) before they become a real problem.

**Why We Need It:** Layer 9 of our architecture — the actual visual interface a person interacts with (upload screens, review screens, dashboards).

**Where We Use It:** The frontend application (planned for Sprint 7).

**Alternatives:** Vue.js, Angular (other popular frontend frameworks).

**Interview Explanation:** "We use Next.js with TypeScript for the frontend — TypeScript's static typing catches a meaningful class of bugs at compile time rather than in production, and Next.js gives us a mature, well-supported React framework."

---

## OpenCV

**Full Form:** Open Source Computer Vision Library.

**Definition:** A widely-used, free toolkit of classical (non-AI) image processing techniques — things like straightening a tilted image, removing noise, adjusting brightness.

**Real-World Analogy:** Think of OpenCV as a professional photo-editing toolbox — a full set of tools for cropping, straightening, and cleaning up an image — but designed to be used by computer code, precisely and automatically, rather than by a human dragging sliders.

**Why We Need It:** Before any AI model sees a document, we need to clean it up — straighten it, remove noise, adjust contrast. This dramatically improves accuracy for every step downstream.

**Where We Use It:** Layer 2 (Preprocessing) and Layer 2.5 (Quality Assessment) of our architecture.

**Alternatives:** PIL/Pillow (a simpler Python image library, good for basic tasks but less powerful for the kind of precise geometric operations — like measuring skew angle — that OpenCV handles well).

**Interview Explanation:** "OpenCV handles our classical image preprocessing — deskewing, denoising, contrast normalization — before any ML model touches the image. It's fast, doesn't require training data, and is the industry standard for this kind of work."

---

## EDA (Exploratory Data Analysis)

**Full Form:** Exploratory Data Analysis.

**Definition:** The practice of carefully looking at your actual data — its patterns, its ranges, its quirks — *before* building any model, so your decisions are based on evidence rather than assumptions.

**Real-World Analogy:** Before a doctor prescribes treatment, they run tests and examine the patient. EDA is that examination step for data — you look before you act.

**Why We Need It:** Sprint 2's real EDA is what caught our two miscalibrated quality-gate rules (the resolution formula and the brightness rule) — problems that only became visible once we actually looked at real data's true properties.

**Where We Use It:** Sprint 2, using a dedicated script (`run_eda.py`) that reports class balance, image dimensions, and brightness/contrast statistics on real data.

**Alternatives:** Skipping EDA entirely and just training a model — a common shortcut that often leads to exactly the kind of hidden mistakes we found and fixed.

**Interview Explanation:** "Before training any model, I run EDA to understand the real data's distribution — class balance, image properties, outliers — because assumptions made without looking at real data are a common and avoidable source of downstream bugs."

---

## OCR (Optical Character Recognition)

**Full Form:** Optical Character Recognition.

**Definition:** Technology that looks at an image containing text and figures out what the actual words are, converting a picture into real, computer-readable text.

**Real-World Analogy:** Think of OCR as teaching a computer to "read" the way a child learns to read — recognizing shapes as letters, letters as words — except done through mathematical pattern recognition rather than human learning.

**Why We Need It:** Without OCR, our system can only look at a document's overall visual shape and texture — it has no idea what the document actually *says*. Sprint 2 proved this directly: adding OCR-derived features improved classification accuracy from 32.5% to 45.4%.

**Where We Use It:** Layer 3 of our architecture, currently powered by Tesseract.

**Alternatives:** PaddleOCR (a deep-learning-based OCR engine we evaluated but couldn't use due to a software compatibility issue — see the Sprint 2 chapter), and commercial cloud OCR services (Google Vision, AWS Textract — not used here, since we wanted a self-contained, reproducible system).

**Interview Explanation:** "OCR converts pixel data into machine-readable text. We use Tesseract, selected after a real, evidence-based benchmark against a stratified real-document sample, rather than choosing based on general reputation alone."

---

## Tesseract

**Definition:** A specific, well-established, open-source OCR engine — the actual software we use to perform OCR in this project.

**Real-World Analogy:** If "OCR" is the general concept of "a machine that reads text from images," Tesseract is one specific, mature machine that does that job — like how "car" is a general concept, and "Toyota Corolla" is one specific model.

**Why We Need It:** It's fast, doesn't require a GPU, is well-documented, and — importantly — our own benchmark testing (Sprint 2) gave us real evidence of both its strengths (usable text extraction) and its limitations (unreliable self-reported confidence scores) on our actual data.

**Where We Use It:** Layer 3, via the `pytesseract` Python wrapper.

**Alternatives:** PaddleOCR (deferred, see above), commercial cloud services.

**Interview Explanation:** "We selected Tesseract after benchmarking it against real, stratified document samples — including deliberately hard, degraded images — measuring word count, confidence, processing time, and failure rate, since RVL-CDIP has no ground-truth transcripts to compute true accuracy against."

---

## PaddleOCR

**Definition:** A more modern, deep-learning-based OCR engine, generally considered strong on difficult, real-world documents.

**Real-World Analogy:** If Tesseract is a reliable, well-tested older car, PaddleOCR is a newer model with more advanced features — but in this project's case, it turned out to have a part (its required `paddlepaddle` software) that simply wasn't compatible with the exact software environment being used.

**Why It Matters Even Though We're Not Using It Yet:** This is an excellent real example of a common real-world engineering situation: a tool looks attractive on paper, but a genuine compatibility problem makes it impractical *right now*. The correct response isn't to force it at all costs — it's to document the decision clearly and design your code so it's easy to add later.

**Where We Planned to Use It:** As a comparison engine in the Sprint 2 OCR benchmark. Our code (`OCREngine` interface) was specifically built so that adding PaddleOCR later requires no changes to the rest of the system — just writing one new file that follows the existing pattern.

**Interview Explanation:** "We designed our OCR benchmarking system with a shared interface so any engine can be swapped in. PaddleOCR was deferred due to a real Python-version compatibility issue with its required dependency — a deliberate, documented trade-off rather than a technical failure, and the architecture remains ready to add it later."

---

## What Should I Remember From This Part?

- Python is the language, JSON/YAML are how we represent data, and FastAPI/Next.js/TypeScript are how the actual application (API and frontend) gets built.
- OpenCV handles classical image cleanup; OCR (via Tesseract) is what actually turns pixels into readable text.
- EDA — genuinely looking at your real data before trusting assumptions — was directly responsible for catching two real bugs in this project.
- Even "we're not using this technology" (PaddleOCR) is a decision worth understanding and explaining clearly — it shows engineering maturity, not failure.

*(Continue to Part 2 of Section 4 for Machine Learning, Deep Learning, and MLOps technologies.)*
# Section 4 (continued): Technology Explainer, Part 2

## Machine Learning

**Definition:** A general approach to building software where, instead of a programmer writing explicit step-by-step rules, the computer learns patterns automatically by looking at examples.

**Real-World Analogy:** Imagine teaching someone to recognize ripe fruit. You could try to write down an exact rule ("a ripe banana is between these two exact shades of yellow"), or you could just show them hundreds of ripe and unripe bananas until they develop their own sense of it. Machine Learning is the second approach — learning from examples rather than explicit rules.

**Why We Need It:** Writing exact rules for "is this document an invoice or a letter?" by hand would be nearly impossible — there's too much natural variation. ML lets the computer figure out the patterns itself from labeled examples.

**Where We Use It:** Layer 4 of our architecture — specifically, our classical ML model (XGBoost).

**Alternatives:** Hand-written rule-based systems (the "old way" — brittle and doesn't generalize well to new variations).

**Interview Explanation:** "Machine Learning lets us build a classifier without manually encoding every possible visual pattern that distinguishes document types — the model learns those patterns from labeled training examples."

---

## Deep Learning

**Definition:** A specific, powerful sub-category of Machine Learning that uses "neural networks" — models loosely inspired by how brain cells connect to each other — that can learn very complex patterns directly from raw data (like pixels), without needing a human to hand-design what to measure first.

**Real-World Analogy:** Going back to the fruit example: classical Machine Learning is like giving someone a checklist of specific measurements to look at (color, size, firmness) and letting them learn from those. Deep Learning is like just showing someone thousands of photos and letting them develop their *own* internal sense of what matters — they might notice something useful that you never would have thought to put on a checklist.

**Why We Need It:** Some patterns are too complex or subtle to hand-design measurements for. Deep Learning can potentially find those patterns on its own, directly from the image.

**Where We Use It:** Layer 4, specifically our ResNet-18 model (Sprint 3).

**Alternatives:** Classical Machine Learning (Sprint 1-2's approach) — genuinely competitive for many problems, and much cheaper to train.

**Interview Explanation:** "Deep Learning lets the model learn its own feature representations directly from pixel data, rather than relying on hand-engineered features — powerful, but typically requiring more data and compute than classical ML."

---

## CNN (Convolutional Neural Network)

**Full Form:** Convolutional Neural Network.

**Definition:** A specific type of neural network architecture designed especially well for images — it looks at small local patches of an image (like a 3x3 group of pixels) and slides that "lens" across the whole image, learning to detect useful patterns like edges, textures, and eventually whole shapes.

**Real-World Analogy:** Imagine reading a book by sliding a small magnifying glass across every line, noticing local patterns (letter shapes) before your brain combines them into words and meaning. A CNN does something conceptually similar — it looks at small local regions first, then combines what it finds into a bigger picture understanding.

**Why We Need It:** Images have a special property — nearby pixels are related to each other (a curve or edge is made of neighboring pixels) — and CNNs are specifically built to take advantage of that, much more efficiently than a generic neural network would.

**Where We Use It:** ResNet-18 (see below) is a type of CNN.

**Alternatives:** Vision Transformers (a newer architecture, described below).

**Interview Explanation:** "CNNs use convolutional filters that exploit spatial locality in images — they're parameter-efficient compared to fully-connected networks and are the standard architecture family for image classification tasks."

---

## ResNet

**Full Form:** Residual Network.

**Definition:** A specific, very well-known and successful family of CNN architectures. Its key innovation is something called "skip connections" — shortcuts that let information flow more easily through a very deep network, solving a problem where very deep networks used to actually get *worse*, not better, as you added more layers.

**Real-World Analogy:** Imagine passing a message down a very long line of people, where each person might slightly garble it (a game of telephone). A "skip connection" is like also passing the original message directly to people further down the line, so they can double check and correct against the original, not just the increasingly garbled version.

**Why We Need It:** ResNet models are well-tested, come with useful "pretrained" versions (see Transfer Learning below), and ResNet-18 specifically is small and fast enough to reasonably fine-tune even on a regular computer without a powerful graphics card.

**Where We Use It:** Sprint 3, as our deep learning classifier, being compared against our classical ML baseline.

**Alternatives:** Vision Transformers, other CNN families (VGG, EfficientNet).

**Interview Explanation:** "We used ResNet-18 for our deep learning baseline — it's lightweight relative to deeper variants like ResNet-50, well-suited to CPU-only fine-tuning, and its skip-connection architecture is a well-understood, proven design."

---

## Vision Transformer (ViT)

**Full Form:** Vision Transformer.

**Definition:** A newer type of neural network architecture, adapted from technology originally built for understanding language (Transformers), applied instead to images — by chopping an image into small patches and treating them somewhat like words in a sentence.

**Real-World Analogy:** If a CNN reads an image like scanning line by line with a magnifying glass, a ViT is more like laying out a jigsaw puzzle's pieces all at once and reasoning about how all the pieces relate to each other simultaneously.

**Why We're Not Using It (Yet):** ViTs generally need *more* training data to show their full advantage compared to CNNs. Given our project's current data scale, ResNet-18 was the safer, more defensible choice for a fair comparison. This isn't a permanent decision — it's a "not yet, given current constraints" decision.

**Interview Explanation:** "We considered a Vision Transformer but chose ResNet-18 given our dataset size — ViTs typically need larger training sets to outperform CNNs, and at our current scale a ViT's disadvantage could reflect data scarcity rather than architecture quality, which would muddy the comparison."

---

## LayoutLM

**Definition:** A specialized AI model designed to understand documents by combining three things together at once: the text itself, its position on the page, and (in some versions) the visual appearance — rather than treating documents like plain, unstructured text.

**Real-World Analogy:** Imagine reading a form. The words "Total:" next to a dollar amount in the bottom-right corner means something very different than the same dollar amount appearing in a random spot in a paragraph. LayoutLM is specifically built to understand this kind of positional meaning.

**Why We Need It (Planned):** For Sprint 4's field extraction task, understanding *where* text sits is critical — this is a more advanced tool than what Sprint 1-3's classification task needed.

**Interview Explanation:** "LayoutLM jointly models text and spatial layout, which is essential for field extraction tasks where meaning depends heavily on position — unlike pure classification, where overall visual/textual patterns are often sufficient."

---

## Transfer Learning and Fine-Tuning

**Definition:** Transfer Learning is the general idea of taking a model that has already learned useful patterns from a large, general dataset, and reusing that learned knowledge for a new, more specific task. Fine-Tuning is the specific process of continuing to train that pretrained model, gently, on your new, smaller dataset.

**Real-World Analogy:** Imagine hiring someone who already has years of general cooking experience, and just training them for a few days on your restaurant's specific menu — versus hiring someone who has never cooked before and training them from absolute zero. The first option is faster and usually works better, because they already understand fundamental skills (like how heat affects food) that transfer directly.

**Why We Need It:** Our ResNet-18 was originally trained on ImageNet — 1.4 million general photos (cats, cars, buildings, and so on). It already understands basic visual concepts like edges, textures, and shapes. Fine-tuning lets us reuse that general knowledge and just teach it the specific, much smaller task of telling document types apart, which needs far less data than training a network completely from scratch.

**Where We Use It:** Sprint 3's entire ResNet-18 approach depends on this.

**Interview Explanation:** "We use transfer learning by starting from ImageNet-pretrained ResNet-18 weights, then fine-tuning on our document dataset — this dramatically reduces the amount of labeled data and compute needed compared to training from random initialization."

---

## Data Augmentation

**Definition:** A technique where you artificially create more training examples by making small, realistic modifications to your existing data — like slightly rotating, cropping, or adjusting the brightness of images — to help a model generalize better and avoid memorizing the exact training examples too rigidly.

**Real-World Analogy:** If you're studying for a test using flashcards, and you only ever see each question phrased in exactly one way, you might memorize the exact phrasing rather than truly understanding the concept. Seeing the same concept phrased several different ways helps you learn the *underlying idea*, not just the specific wording. Data augmentation does something similar for images.

**Why It Matters:** It's a standard, well-understood technique for making deep learning models more robust, especially useful when you don't have a huge amount of training data (relevant to our project's current data scale).

**Where It Could Apply:** A natural next improvement for Sprint 3's ResNet training, and a common technique in real-world computer vision projects generally.

**Interview Explanation:** "Data augmentation artificially expands training diversity through label-preserving transformations — rotation, cropping, brightness jitter — which helps reduce overfitting, particularly valuable with limited training data."

---

## scikit-learn

**Definition:** A widely-used, free Python library providing many classical Machine Learning tools — algorithms, evaluation metrics, data-splitting utilities — all in one consistent, easy-to-use package.

**Real-World Analogy:** Think of scikit-learn as a well-organized toolbox of general-purpose ML tools, the way a mechanic has a standard toolbox of wrenches and screwdrivers that work across many different car models.

**Why We Need It:** We use it constantly for supporting tasks: splitting data into training/testing sets, encoding text labels into numbers a model can use, and computing evaluation metrics (accuracy, F1 score, and more — explained below).

**Where We Use It:** Throughout the ML pipeline, particularly in `train_baseline.py` and `train_resnet.py`.

**Interview Explanation:** "scikit-learn provides the supporting ML utilities — label encoding, train/test splitting, and standard evaluation metrics — that sit around our core models (XGBoost, ResNet)."

---

## XGBoost

**Full Form:** eXtreme Gradient Boosting.

**Definition:** A very popular, powerful classical Machine Learning algorithm that builds many small, simple decision-making models (called decision trees) one after another, where each new one specifically tries to fix the mistakes of the ones before it.

**Real-World Analogy:** Imagine a team of doctors reviewing a diagnosis one after another. The first doctor makes an initial guess. The second doctor focuses specifically on the cases the first doctor probably got wrong. The third focuses on what's still being missed. By the end, the *combined* opinion of the whole team is usually much better than any single doctor alone. That's roughly the idea behind "boosting."

**Why We Need It:** It's fast, doesn't need a huge amount of data to work reasonably well, and is a very strong, well-respected baseline for classical Machine Learning on structured, tabular data (like our hand-designed image measurements).

**Where We Use It:** Layer 4, as our classical ML classifier (Sprint 1-2).

**Alternatives:** Random Forests (a related, somewhat simpler technique), plain logistic regression (much simpler, usually less accurate for complex problems).

**Interview Explanation:** "XGBoost is our classical ML baseline — a gradient-boosted decision tree ensemble, chosen for its strong out-of-the-box performance on tabular features and fast training time, giving us a real, meaningful baseline to compare deep learning against."

---

## PyTorch

**Definition:** One of the two most popular free software frameworks (the other being TensorFlow) for building and training deep learning neural networks.

**Real-World Analogy:** If building a neural network from absolute scratch is like building a car engine from raw metal, PyTorch is like a well-stocked engine-building workshop, with the heavy, complex, error-prone parts (like calculating how to adjust millions of internal numbers during training) already built and thoroughly tested for you.

**Why We Need It:** It's the tool we use to actually build, train, and run our ResNet-18 model in Sprint 3.

**Where We Use It:** `train_resnet.py`.

**Alternatives:** TensorFlow/Keras (the other major deep learning framework — similarly capable, different style).

**Interview Explanation:** "We use PyTorch for our deep learning pipeline — it's the dominant framework in current ML research and has excellent support through torchvision for pretrained computer vision models like ResNet."

---

## Hugging Face

**Definition:** A company and open platform that hosts a huge library of pretrained AI models and datasets, along with tools (like the `datasets` library) that make downloading and using them much easier.

**Real-World Analogy:** Think of Hugging Face as a big, well-organized public library — instead of every researcher building their own model or dataset completely from scratch, they can find and reuse high-quality, pre-built ones that others have already created and shared.

**Why We Need It:** We used Hugging Face's tools to download our real dataset (RVL-CDIP) in Sprint 2.

**A Real Complication We Hit:** The dataset's original "loading script" method stopped being supported by newer versions of Hugging Face's `datasets` software. We had to adapt — downloading the raw data files directly instead and writing our own logic to organize them, which actually ended up being more transparent and controllable than the original approach.

**Interview Explanation:** "We used the Hugging Face ecosystem to source our RVL-CDIP dataset, adapting our download approach when the original dataset-script loading method was deprecated — a good example of a dependency-driven design change handled without major disruption."

---

## Confusion Matrix

**Definition:** A table that shows exactly what a classification model got right and wrong, broken down by category — not just an overall accuracy number, but *which* categories get confused with *which other* categories.

**Real-World Analogy:** Imagine a teacher grading a multiple-choice test, but instead of just reporting "you got 70% right," they show you exactly which questions you missed and what wrong answer you picked instead — this is much more useful for actually understanding your mistakes.

**Why It Matters:** A single accuracy number can hide important problems. A confusion matrix might reveal, for example, that our model confuses "letter" and "memo" documents a lot (which makes sense — they're visually similar) while never confusing "letter" with "invoice" (which also makes sense — they look very different).

**Where We Use It:** Logged as part of every model training experiment, saved and tracked via MLflow.

**Interview Explanation:** "Beyond aggregate accuracy, I always review the confusion matrix — it reveals systematic, class-specific error patterns that a single scalar metric can hide."

---

## Precision, Recall, and F1 Score

**Definitions:**
- **Precision** answers: "Of everything the model *said* was Category X, how much actually *was* Category X?"
- **Recall** answers: "Of everything that actually *was* Category X, how much did the model *correctly identify*?"
- **F1 Score** is a single number that balances Precision and Recall together, useful when you want one overall number but don't want to just look at raw accuracy alone.

**Real-World Analogy:** Imagine a fishing net designed to catch only salmon.
- **High Precision, Low Recall:** The net catches very few fish, but almost everything it catches really is salmon. (It's careful, but misses a lot of real salmon too.)
- **Low Precision, High Recall:** The net catches almost every salmon in the lake, but also scoops up a ton of other fish that aren't salmon. (It's thorough, but sloppy.)
- **F1 Score** tries to reward a net that does reasonably well at *both* being careful and being thorough, rather than being great at only one.

**Why It Matters:** For a 16-category document classification problem like ours, plain accuracy can be misleading if categories are imbalanced. We specifically track "macro" versions of these metrics — meaning we calculate the score for each of the 16 categories separately and then average them, so a category with fewer examples doesn't get unfairly ignored.

**Interview Explanation:** "We report macro-averaged precision, recall, and F1 alongside accuracy, since macro-averaging treats every class equally regardless of how many examples it has — important for a balanced but multi-class problem like ours."

---

## ROC-AUC

**Full Form:** Receiver Operating Characteristic — Area Under the Curve.

**Definition:** A metric that measures how well a model can distinguish between classes across every possible confidence threshold, not just at one fixed cutoff point.

**Real-World Analogy:** Imagine testing a smoke detector not just at one specific sensitivity setting, but across its *entire range* of possible sensitivity settings, to see how well it generally separates "there's a fire" from "there's no fire" overall — regardless of exactly where you set the alarm threshold.

**Why It Matters:** It gives a threshold-independent view of model quality — useful for deep-diving into a model's behavior beyond a single accuracy snapshot.

**Where We Use It:** Part of Sprint 3's full metric comparison between the classical ML model and the deep learning model.

**Interview Explanation:** "ROC-AUC gives us a threshold-independent measure of separability between classes, complementing accuracy and F1 which are tied to a specific decision threshold."

---

## MLflow

**Definition:** A free, widely-used tool for tracking Machine Learning experiments — automatically recording what settings were used, what the results were, and saving the trained model itself, all in an organized, searchable way.

**Real-World Analogy:** This is the "lab notebook" analogy from Section 2 — a scientist carefully recording every experiment's setup and results, except MLflow does this automatically and reliably, instead of relying on a human remembering to write things down (and remembering correctly).

**Why We Need It:** Machine Learning involves running many experiments. Without proper tracking, it's very easy to lose track of "wait, which settings gave us that good result three days ago?"

**Where We Use It:** Every single model training run in this project (Sprint 1's XGBoost baseline, Sprint 2's OCR-enriched version, Sprint 3's ResNet-18) is logged to MLflow.

**A Real Complication We Hit:** A newer version of MLflow stopped supporting the simple "just save files to a folder" tracking method we originally used, requiring a switch to a small database file instead. This is a good, real example of software dependencies changing over time and needing adaptation — a normal part of maintaining any real project.

**Interview Explanation:** "MLflow tracks every experiment's hyperparameters, metrics, and model artifacts — critical for reproducibility and for making an evidence-based case when comparing model versions."

---

## Docker

**Definition:** A tool for packaging an entire application — code, dependencies, and settings — into a single, portable "container" that runs identically no matter what computer it's placed on.

**Real-World Analogy:** Imagine shipping a fully furnished, self-contained shipping container instead of a loose pile of furniture — it doesn't matter what truck or ship carries it, or what country it arrives in, everything inside stays exactly as packed.

**Why We Need It (Planned):** This project has already hit several "it works on my machine, but not on yours" style problems (like Python version compatibility issues with certain libraries). Docker is specifically designed to prevent exactly this class of problem for the final, deployed system.

**Where We'll Use It:** Sprint 8 (MLOps hardening).

**Interview Explanation:** "Docker containerization ensures reproducible environments across development and deployment — eliminating dependency drift issues, which this project has genuinely encountered with libraries like PyTorch and PaddleOCR across different Python versions."

---

## GitHub Actions

**Definition:** A tool that automatically runs checks (like your test suite) every time code changes are made, without a human needing to remember to run them manually.

**Real-World Analogy:** Imagine a quality-control inspector who automatically checks every single item coming off a factory line, every time, without ever forgetting or getting tired — rather than relying on a human to remember to spot-check things occasionally.

**Why We Need It (Planned):** As the codebase grows, it becomes increasingly important to make sure a change in one place doesn't silently break something else. Automated testing catches this immediately.

**Where We'll Use It:** Sprint 8.

**Interview Explanation:** "GitHub Actions gives us continuous integration — every code change is automatically tested, catching regressions before they reach the main codebase, rather than relying on manual testing discipline."

---

## MLOps

**Full Form:** Machine Learning Operations.

**Definition:** The overall discipline of reliably building, tracking, deploying, and monitoring Machine Learning systems in a professional, repeatable way — as opposed to just training a model once in a notebook and never thinking about it again.

**Real-World Analogy:** There's a big difference between a home cook making a great meal once, versus a restaurant that can reliably, consistently produce that same great meal for hundreds of customers every single day, tracking ingredients, adjusting for problems, and maintaining quality over time. MLOps is what turns a one-off good model into a reliable, maintainable, production system.

**Why We Need It:** This is a big part of what separates a portfolio project that looks impressive once from one that demonstrates genuine, professional engineering maturity.

**Where We Use It:** MLflow (experiment tracking, already in use), Docker and GitHub Actions (planned, Sprint 8), plus the whole disciplined, documented approach to development used throughout this entire project.

**Interview Explanation:** "MLOps practices — experiment tracking, containerization, CI/CD, and monitoring — are what make an ML system maintainable and trustworthy over time, not just accurate in a single evaluation."

---

## Confidence Calibration

**Definition:** The property of a model's confidence scores actually matching real-world accuracy — if a model says it's "90% confident" about a batch of predictions, roughly 90% of those predictions should actually be correct.

**Real-World Analogy:** Back to the weather forecaster analogy from Section 2 — if they say "70% chance of rain" and it only rains 40% of the time they say that, their confidence numbers can't be trusted, even if their overall yes/no guesses are decent.

**Why It Matters Enormously For This Project:** Our entire human-in-the-loop safety design (Section 1) depends on trustworthy confidence numbers. If a document gets auto-approved because the model reported "95% confident" but that number doesn't actually mean what it claims, the whole safety mechanism silently fails.

**Where We'll Use It (Planned):** Sprint 5.

**Interview Explanation:** "Raw model output probabilities are not automatically well-calibrated — confidence calibration validates and corrects this, which is essential for any system using confidence thresholds to make automated decisions."

---

## Expected Calibration Error (ECE)

**Full Form:** Expected Calibration Error.

**Definition:** A single number that summarizes how far off a model's confidence scores are from being truly calibrated (see above), across many predictions.

**Real-World Analogy:** If Confidence Calibration is the *concept* of the weather forecaster being trustworthy, ECE is the specific report card grade that measures exactly how far off they've been, on average, across all their past forecasts.

**Why It Matters:** It gives us one clear, trackable number to know whether our calibration is improving or getting worse over time.

**Where We'll Use It (Planned):** Sprint 5, with a target of ECE less than or equal to 0.05 (meaning our confidence scores should be, on average, within 5 percentage points of true accuracy).

**Interview Explanation:** "ECE quantifies calibration quality as a single scalar by binning predictions by confidence and measuring the gap between predicted confidence and observed accuracy within each bin."

---

## Brier Score

**Definition:** Another way of measuring how good a model's confidence scores are, that considers both calibration (are the numbers trustworthy?) and sharpness (is the model actually decisive, rather than always just saying "50-50" to be safe?) together in one combined number.

**Real-World Analogy:** A weather forecaster who always says "50% chance of rain" every single day might be *perfectly calibrated* on average (it does rain about half the time overall) but is completely useless for actual decision-making, because they're never confident about *anything* specific. The Brier Score would rightly penalize this "always safe, never useful" forecaster, unlike calibration measures alone.

**Where We'll Use It (Planned):** Sprint 5, alongside ECE, since the two metrics catch slightly different kinds of problems.

**Interview Explanation:** "Brier Score is a proper scoring rule combining calibration and sharpness — unlike ECE alone, it penalizes a model that achieves calibration by being uninformative, which matters for a system that needs decisive, actionable confidence scores."

---

## Temperature Scaling

**Definition:** A simple, standard technique for fixing miscalibrated confidence scores after a model is already trained — by learning one single adjustment number (the "temperature") that either softens (makes less extreme) or sharpens (makes more extreme) the model's raw confidence outputs to better match real-world accuracy.

**Real-World Analogy:** Imagine someone who consistently overstates their confidence — always saying "I'm 99% sure!" even when they're really more like 70% sure. Temperature Scaling is like learning one simple, consistent "correction factor" to translate their overconfident statements back into honest, trustworthy ones — without needing to retrain their entire underlying knowledge, just adjusting how they express their confidence.

**Why We Chose It (Planned):** It's the simplest correct approach for this kind of correction, compared to more complex alternatives (like Platt Scaling or Isotonic Regression), and is well-suited for a first pass at this problem.

**Interview Explanation:** "Temperature scaling is a simple post-hoc calibration method — a single learned scalar parameter that rescales the model's logits before the final softmax, correcting over- or under-confidence without altering the model's actual predictions."

---

## Human-in-the-Loop

**Definition:** A system design pattern where AI makes most decisions automatically, but is specifically designed to recognize its own uncertainty and route those uncertain cases to a human for review, rather than trying to handle 100% of cases with no human involvement at all.

**Real-World Analogy:** The airport security X-ray scanner analogy from Section 1 — most bags pass through automatically, but anything the scanner isn't sure about gets flagged for a human to physically check.

**Why It's Central to This Whole Project:** It's not just one technical feature — it's the core design philosophy shaping nearly every decision in this project, from the quality gate, to confidence scoring, to the planned review-queue interface.

**Interview Explanation:** "Human-in-the-loop design routes low-confidence predictions to human review rather than forcing full automation — this is only trustworthy if the underlying confidence scores are properly calibrated, which is why calibration work (Sprint 5) is treated as core, not optional."

---

## Vector Database, Embedding, RAG, and LLM (Planned / Stretch Features)

These four terms go together, so let's cover them as a group.

**Embedding:** A way of converting something (like a piece of text or an image) into a list of numbers that captures its *meaning*, such that similar things end up with similar number-lists. **Analogy:** Imagine giving every book in a library a set of coordinates on a giant map, positioned so that books about similar topics end up physically near each other. An embedding does this mathematically, for meaning rather than physical topics.

**Vector Database:** A specialized database built specifically to store these number-lists (embeddings) and quickly find "which stored items are most similar to this new one?" **Where we use it:** ChromaDB, for detecting duplicate documents (Layer 5) by finding documents with very similar embeddings to one already in the system.

**LLM (Large Language Model):** A type of very large, powerful AI model trained on huge amounts of text, capable of understanding and generating human language (this is the technology behind tools like ChatGPT).

**RAG (Retrieval-Augmented Generation):** A technique where, instead of asking an LLM to answer purely from what it memorized during training, you first *retrieve* relevant, specific information (using a vector database) and give that to the LLM as context, so it can give a more accurate, grounded answer.

**Why These Are "Planned / Stretch":** Sprint 11+ envisions an optional feature — letting a user ask natural-language questions about a processed document ("What's the payment due date on this invoice?") using RAG. This is intentionally saved for last, after the core document-understanding pipeline is solid, rather than being built first just because it's currently a popular, exciting technology.

**Interview Explanation:** "Our stretch-goal LLM Q&A feature would use RAG — retrieving relevant extracted document content via vector similarity search, then passing that as grounded context to an LLM, rather than relying on the LLM's raw memorized knowledge, which reduces hallucination risk for document-specific questions."

---

## What Should I Remember From This Whole Section?

- Machine Learning and Deep Learning are related but different: ML broadly means "learning from examples," while Deep Learning specifically means using neural networks that can learn very complex patterns directly from raw data like pixels.
- Confidence Calibration, ECE, Brier Score, and Temperature Scaling are all connected to one central idea: **making sure a model's stated confidence can actually be trusted** — which is genuinely central to this whole project's safety design.
- MLOps tools (MLflow, Docker, GitHub Actions) exist to make ML work reliable and repeatable over time, not just correct once.
- Some technologies (LayoutLM, PaddleOCR, RAG/LLM) are deliberately saved for later sprints — using the right tool at the right time is itself a skill, not a delay.
# Section 5: How Everything Connects

## The Big Picture Dependency Map

Every technology in this project exists because something *before* it needed it, and something *after* it depends on it. Understanding this chain is what turns a list of buzzwords into real understanding. Here's the full dependency map, with the reasoning at every arrow.

```
   Real Document Dataset (RVL-CDIP)
              |
              |  "We need real examples to learn from"
              v
   OpenCV Preprocessing
              |
              |  "A clean image is easier for everything downstream"
              v
   Document Quality Assessment (the Gate)
              |
              |  "Don't waste effort on unreadable documents"
              v
   OCR (Tesseract)
              |
              |  "We need the actual text, not just the picture"
              v
   Feature Engineering
   (turning raw image + text into structured measurements)
              |
              |  "ML models need organized, numeric input"
              v
   Classical Machine Learning (XGBoost)
              |
              |  "We need a real baseline before trying something fancier"
              v
   Deep Learning (ResNet-18)
              |
              |  "Is a more complex model actually worth it? Prove it with evidence."
              v
   Confidence Calibration & Explainable AI
              |
              |  "A prediction is only useful if we know how much to trust it, and why"
              v
   MLOps (MLflow, Docker, GitHub Actions)
              |
              |  "Make all of the above reliable, repeatable, and trackable over time"
              v
   Deployment (Real, Live System)
```

## Why Every Step Is Required (Not Optional)

**Why not skip straight to Deep Learning?**
Because you wouldn't know if it's actually *better* than something simpler, and simpler is usually cheaper to run and easier to explain. Sprint 1-2's classical ML baseline gives Sprint 3's deep learning model something real to prove itself against.

**Why not skip the Quality Gate and just run OCR on everything?**
Because a genuinely unreadable image will still produce *some* OCR output — just wrong, garbage output — and a downstream model might confidently act on that garbage. The Quality Gate stops bad input before it can quietly cause a bad, confidently-wrong decision.

**Why not skip Confidence Calibration?**
Because without it, "the model is 95% confident" might be a meaningless or even misleading number. The entire human-in-the-loop safety design (Section 1) depends on this number actually meaning what it says.

**Why not skip MLOps and just train models manually?**
Because without proper tracking, you lose the ability to know *which* version of a model is currently running, *why* it was chosen over other versions, and whether a new change actually made things better or worse. This becomes catastrophic at any real scale.

## A Second View: How a Single Document Flows Through Every Piece

This is the same idea as the flow diagram in Section 1, but now labeled with the actual technology responsible for each step:

```
Document Upload
      |
      v
[FastAPI: Ingestion]  --------- Layer 1
      |
      v
[OpenCV: Preprocessing]  ------ Layer 2
      |
      v
[OpenCV: Quality Gate]  ------- Layer 2.5
      |
      v
[Tesseract: OCR]  ------------- Layer 3
      |
      v
[XGBoost or ResNet: Classify + Extract]—Layer 4
      |
      v
[Business Rules + ChromaDB: Validate] --- Layer 5
      |
      v
[SHAP + Calibration: Explain & Score] --- Layer 6
      |
      v
[SQLite/Postgres: Persist] ---- Layer 7
      |
      v
[FastAPI: API] ----------------- Layer 8
      |
      v
[Next.js: Frontend Display] --- Layer 9

  (MLflow, Docker, GitHub Actions run alongside everything, all the time --- Layer 10)
```

---

# Section 6: Complete Project Roadmap

This section lays out every sprint that's planned but not yet built, in more depth than Section 3's brief summary table—specifically focused on what's coming, why it matters, and what you'll get out of it.

## Sprint 4: Layout-Aware Field Extraction

**What We're Building:** The system that pulls out specific fields (vendor name, invoice date, total amount) using real, labeled data (the SROIE dataset) and a layout-aware model (LayoutLM).

**Why It's Needed:** Classification tells you *what kind* of document you have. Extraction tells you *what it actually says*. This is the step that turns "this is an invoice" into genuinely usable business data.

**Technologies Involved:** LayoutLM, continued use of the OCR pipeline from Sprint 2, confidence scoring extended to individual extracted fields (not just the whole-document classification).

**Expected Learning:** Understanding how spatial position changes meaning in documents, and the real trade-off between simple rule-based extraction (fast, easy to understand, but brittle) versus learned extraction models (more powerful, but need labeled training data).

**Expected Interview Value:** "How would you extract structured fields from unstructured documents?" is a genuinely common interview question in AI/ML roles touching document processing—this sprint gives you a real, detailed answer with actual numbers.

**Expected Resume Value:** "Built layout-aware field extraction achieving [X]% field-level accuracy on structured financial documents"—a concrete, measurable claim.

## Sprint 5: Confidence Calibration, Explainability & Validation

**What We're Building:** Calibration curves, Expected Calibration Error measurement, Temperature Scaling, SHAP-based explanations, and business-rule validation (math checks, duplicate detection).

**Why It's Needed:** This is what makes the entire human-in-the-loop safety design from Section 1 actually trustworthy, not just theoretically nice.

**Technologies Involved:** SHAP, calibration techniques (already explained in detail in Section 4).

**Expected Learning:** Why raw model confidence scores can't be blindly trusted, and the standard techniques for fixing that.

**Expected Interview Value:** This is genuinely advanced material—most candidates can talk about model accuracy, but far fewer can speak fluently about calibration. This sprint gives you real depth here.

**Expected Resume Value:** "Implemented confidence calibration (ECE-validated) and explainable AI for a regulated-industry-ready document platform."

## Sprint 6: Backend API & Persistence

**What We're Building:** The actual FastAPI backend exposing the whole pipeline as usable API endpoints, plus the database schema for storing documents, extracted data, and correction history.

**Why It's Needed:** All the ML work so far has been scripts you run manually. This sprint turns it into an actual, callable service that a real application (or another system) could use.

**Technologies Involved:** FastAPI, SQLite (with a design ready to grow into PostgreSQL).

**Expected Learning:** How to design APIs for slow, asynchronous ML processes (a document might take several seconds to process—the API can't just make the user's browser freeze and wait).

**Expected Interview Value:** API design for ML systems specifically (not just generic web APIs) is a distinct, valuable skill.

## Sprint 7: Frontend—Upload, Review & Queue Screens

**What We're Building:** The actual visual screens—upload, the split-view document review screen with confidence-colored fields, and the queue of documents waiting for human review.

**Why It's Needed:** This is the first point where the whole system becomes an actual, usable product—a person can genuinely upload a document and see it through the whole journey described in Section 1.

**Technologies Involved:** Next.js, TypeScript, connected to the Sprint 6 API.

**Expected Learning:** How to design a user interface specifically for *uncertain* AI outputs—showing confidence, allowing correction—which is meaningfully different from designing a UI for deterministic, always-correct software.

## Sprint 8: MLOps Hardening

**What We're Building:** Docker containers for the whole system, automated testing via GitHub Actions, and proper model versioning through MLflow's model registry.

**Why It's Needed:** Makes the entire system reliably reproducible—"it works on my machine" stops being a risk.

**Technologies Involved:** Docker, GitHub Actions, MLflow model registry.

## Sprint 9: Analytics Dashboard & Line-Item Extraction

**What We're Building:** A dashboard showing business metrics (how many documents processed, what's the Straight-Through-Processing rate—meaning the percentage handled with zero human touch), plus extraction of line-item tables (like the individual rows on an invoice), using the CORD dataset.

**Why It's Needed:** Adds the business-reporting layer that makes this genuinely useful to a manager, not just an engineer, and handles a harder extraction case (structured tables, not just single fields).

## Sprint 10: Deployment & Monitoring

**What We're Building:** Actually deploying the system somewhere live and accessible, plus basic monitoring—watching for signs that the model's real-world performance is silently degrading over time (called "drift").

**Why It's Needed:** A model that only ever ran on a laptop isn't a finished product. This sprint makes it real and watched.

## Sprint 11+ (Stretch): LLM Document Q&A

**What We're Building:** An optional feature letting a user ask natural-language questions about a document ("What's the payment terms on this invoice?"), using Retrieval-Augmented Generation (RAG).

**Why It's a Stretch Goal, Not Core:** It's exciting technology, but it's intentionally saved for last, after the core, more foundational document-understanding pipeline is solid. This ordering itself is a good lesson: don't chase the newest, most exciting technology before your fundamentals are genuinely working.

---

## What Should I Remember From These Two Sections?

- Every technology in this project exists because of a real "why" that traces back to the previous step's output and the next step's needs—nothing is included just because it's trendy.
- The roadmap is intentionally ordered: foundational, boring-but-essential work (quality gates, calibration, MLOps) comes before exciting, headline-grabbing features (LLM Q&A)—this ordering itself reflects mature engineering judgment.
- Each future sprint has a clear, specific "why"—you should always be able to answer "why does this sprint exist?" in one sentence.
# Section 7: Interview Preparation

This section organizes interview questions by sprint, at three difficulty levels, with model answers grounded in this actual project's real details and numbers—not generic textbook answers.

---

## Sprint 0 (Product Design) Questions

**Beginner:** "What is Intelligent Document Processing?"
*Answer:* "IDP is AI-powered software that automatically reads, classifies, and extracts structured data from documents like invoices or forms, replacing manual data entry."

**Intermediate:** "How did you scope your MVP for this project?"
*Answer:* "I split features into Must Have, Should Have, and Nice to Have. Must Have was the smallest set that's genuinely useful end-to-end: upload, preprocessing, classification, core field extraction, confidence scoring, and human review. Anything not essential to that core loop—like per-vendor templates or multi-language support—was deliberately deferred."

**Advanced:** "Why did you choose a human-in-the-loop design instead of full automation?"
*Answer:* "Full automation optimizes for zero human involvement, but in a regulated or high-stakes context like financial documents, wrong silent automation is more costly than a human touchpoint on uncertain cases. Human-in-the-loop routes only low-confidence predictions to review, which requires the confidence scores themselves to be calibrated—that's why calibration became a first-class architectural concern, not an afterthought."

---

## Sprint 1 (Environment, Data, CV, Quality Gate) Questions

**Beginner:** "Why did you use fake/synthetic data before real data?"
*Answer:* "To validate that the pipeline's code was wired together correctly, separately from whether the model performs well. Using obviously-fake data made it easy to tell if a suspiciously good or bad result meant a code bug versus a real modeling issue."

**Intermediate:** "What's the difference between a unit test passing and a feature actually working?"
*Answer:* "A unit test can prove one piece of code behaves correctly in isolation, but it doesn't prove that piece is actually being called by the rest of the system. In this project, the Document Quality Assessment module had full test coverage but wasn't wired into the real pipeline—caught during a code review, not by the tests themselves. Since then, any pipeline-critical module needs at least one test that exercises it through the real entry point, not just its own test file."

**Advanced:** "Walk me through a bug you found and fixed in this project."
*Answer:* "During review, I found that `rotation_applied_degrees`—how much correction was applied during deskewing—was being used as if it were the *residual* skew remaining after correction, a different quantity. A well-corrected document with 8 degrees applied would be flagged as having 8 degrees of remaining skew, backwards. I fixed it by adding a fresh skew measurement taken *after* correction, and added regression tests confirming the two values are now genuinely different and behave correctly under both normal and capped-correction cases."

---

## Sprint 2 (Real Data, OCR) Questions

**Beginner:** "What is OCR and why do you need it?"
*Answer:* "OCR, Optical Character Recognition, converts images of text into machine-readable text. Without it, the system only sees the document's visual shape, not what it actually says—and adding OCR-derived features improved our classification accuracy from 32.5% to 45.4% in this project."

**Intermediate:** "How did you choose between OCR engines?"
*Answer:* "I built a benchmark with 400 real images, stratified by document class and by difficulty—using our own quality gate score to define 'hard' versus 'easy' images, so the test genuinely stressed the engine on realistic degraded documents, not just easy ones. Since RVL-CDIP has no ground-truth transcripts, I measured proxy metrics: word count, mean confidence, processing time, and failure rate, rather than true accuracy."

**Advanced:** "You found that OCR confidence didn't correlate with document difficulty. What does that mean for system design?"
*Answer:* "It means you can't treat an OCR engine's self-reported confidence as a reliable proxy for input quality—word count dropped 2.4x on hard versus easy documents, but confidence stayed essentially flat, correlation near zero. That's exactly why the platform has an independent Document Quality Assessment layer rather than relying on OCR-native confidence: two independent signals catch what one unreliable signal would miss. It's also a good example of a subtlety worth stating explicitly in an interview: a feature being an unreliable *quality* signal doesn't mean it's a useless *classification* feature—we still included OCR confidence as a model input, and it contributed to a real accuracy gain."

---

## Sprint 3 (Deep Learning) Questions

**Beginner:** "What's the difference between classical Machine Learning and Deep Learning?"
*Answer:* "Classical ML, like our XGBoost model, learns from hand-designed measurements someone chose in advance—blur level, edge density, and so on. Deep Learning, like our ResNet-18, learns directly from raw pixels and discovers its own useful patterns, without a human specifying what to measure first."

**Intermediate:** "Why did you choose ResNet-18 over a Vision Transformer?"
*Answer:* "Vision Transformers typically need more training data to show their advantage over CNNs. Given our data scale, using a ViT risked confounding the comparison—a weaker ViT result might just reflect insufficient data, not a genuine architecture disadvantage. ResNet-18 was the safer, more defensible choice for a fair, interpretable comparison against our classical baseline."

**Advanced:** "How did you handle training on a machine with no dedicated GPU?"
*Answer:* "I confirmed the hardware constraint directly—no NVIDIA GPU, so CUDA acceleration wasn't available—rather than assuming. I designed the training to default to a frozen backbone (only fine-tuning the final layer, which is dramatically cheaper on CPU), used a reduced input resolution, and built the script to measure real per-batch timing after just a few batches, projecting total training time before committing to a full run, with an automatic stop-and-warn if the projection exceeded a configurable time budget. This avoids both guessing at timing and silently running for hours on unsuitable hardware."

---

## Sprint 4 (Field Extraction) Questions

**Beginner:** "What's the difference between document classification and field extraction?"
*Answer:* "Classification tells you what type of document you have—for example, that it's a receipt. Field extraction tells you what the document actually says—the vendor name, the date, the total amount—turning it into structured, usable data rather than just a category label."

**Intermediate:** "Your rule-based extraction scored very differently across fields—64.3% for date but only 11.9% for vendor. Why?"
*Answer:* "It comes down to how strong an anchor pattern each field has. Date has a recognizable, fairly consistent format I could match with a regular expression. Total has a keyword ('total') plus a number pattern to anchor on, though multiple candidate numbers on a receipt—subtotal, tax, total—can confuse it. Vendor has no reliable keyword or format signal at all—it's just 'the business name, usually near the top'—which is a much weaker heuristic by design. This wasn't a surprise; I predicted this ordering before running the experiment, which made the real result a confirmation rather than a mystery."

**Advanced:** "Walk me through a debugging case where a result looked wrong. How did you find the actual cause?"
*Answer:* "My rule-based address extractor came back with an exact 0% accuracy across 361 real receipts—not just low, but exactly zero, which is a mathematical red flag rather than 'just a weak heuristic.' Instead of guessing at a fix, I pulled real predicted-versus-ground-truth pairs from the results and read them directly. The predicted text turned out to be genuinely correct address fragments—just incomplete, cut off after one line, while the real addresses in this dataset are consistently written across two or three lines. That single piece of evidence ruled out OCR quality, dataset labeling, and scoring-logic bugs immediately, and pointed straight at the real cause: my extractor only ever returned a single line, so it could never exactly match a multi-line ground truth, no matter how accurate that one line was. I fixed it to gather multiple consecutive address-like lines with a clear stopping condition, and caught two more bugs—over-eager line gathering, and doubled punctuation from joining—while testing that fix, before it ever touched real data again. The result went from 0% to 1.4%, which is a real fix, even though the number is still low for a separate, well-understood reason: exact-match scoring on a multi-line field is far less forgiving than on a single value, so any one OCR error anywhere in the gathered lines still fails the whole comparison."

---

## General Cross-Sprint Questions

**Beginner:** "What does this whole project do, in one sentence?"
*Answer:* "It's a document intelligence platform that automatically classifies and extracts structured data from scanned documents like invoices, flagging uncertain cases for human review instead of trying to be perfect alone."

**Intermediate:** "What was the hardest technical problem you solved in this project?"
*Answer:* "Getting a real download and file-organization pipeline working for the RVL-CDIP dataset after Hugging Face deprecated the dataset's original loading-script method. I had to find the raw archive and label files directly, parse them myself, and, after an initial wrong assumption about the archive's internal folder structure was caught by a fail-fast sanity check before a costly re-download, get the real file paths correct against actual evidence rather than guessing again."

**Advanced:** "How do you approach debugging a machine learning pipeline when something looks wrong?"
*Answer:* "I isolate variables. When comparing the OCR-enriched model against the baseline, I held the exact same 1,600-image sample, seed, and split fixed, changing only the feature set, so any accuracy change could be attributed to the new features alone, not sampling variance. I also distinguish 'is my code broken' from 'is my model just not good enough' by testing pipeline mechanics on synthetic data separately from testing real model performance on real data—conflating those two questions makes debugging much harder than it needs to be."

---

## What Should I Remember From This Section?

- Interview answers grounded in real numbers and real bugs from your own project are far stronger than generic textbook answers—use the specifics in this handbook.
- Advanced answers should show *judgment*, not just knowledge—explaining *why* a decision was made, not just *what* was done.
- Being able to talk honestly about a bug you found and fixed is more impressive than pretending everything worked perfectly the first time.
# Section 8: Cheat Sheets

Quick-reference pages for fast revision. Each page is meant to be readable on its own, in under a minute.

---

## Cheat Sheet 1: One-Page Sprint Summary

| Sprint | Goal | Key Result |
|---|---|---|
| **0** | Design the product before coding | Full product design: personas, MVP, architecture, roadmap |
| **1** | Build and test the pipeline mechanics with fake data | Pipeline works end-to-end; caught a critical wiring bug in review |
| **2** | Validate with real data; integrate OCR | Real accuracy: 32.5% baseline to 45.4% with OCR features |
| **3** | Compare Deep Learning against the classical baseline | ResNet-18 beat classical ML: 49.7% vs 45.4% accuracy, at ~100x training / ~315x inference cost |
| **4** | Extract structured fields, not just classify | Rule-based baseline complete (date 64.3%, total 28.3%, vendor 11.9%, address 1.4%); LayoutLM comparison pending |
| **5** | Make confidence scores trustworthy | ResNet-18 ECE=0.0243 (within target); XGBoost ECE=0.2031 (overconfident, tracked as debt); SHAP: ocr_mean_confidence and ocr_word_count top features; width/height/approx_dpi zero SHAP |
| **6** (planned) | Build the real backend API | FastAPI + database |
| **7** (planned) | Build the real frontend | Next.js upload/review/queue screens |
| **8** (planned) | Make everything reproducible | Docker, GitHub Actions, MLflow registry |
| **9** (planned) | Add analytics + table extraction | Dashboard, CORD-based line items |
| **10** (planned) | Go live | Deployment + monitoring |
| **11+** (stretch) | Optional LLM document Q&A | RAG-based natural language querying |

---

## Cheat Sheet 2: One-Page Architecture Summary

| Layer | Job | Tech |
|---|---|---|
| 1. Ingestion | Accept and store uploads | FastAPI |
| 2. Preprocessing | Clean the image | OpenCV |
| 2.5. Quality Gate | Reject unreadable input | OpenCV |
| 3. OCR | Read the text | Tesseract |
| 4. Classify/Extract | What is it? What does it say? | XGBoost, ResNet-18 |
| 5. Validation | Business-rule sanity checks | Custom rules + ChromaDB |
| 6. Confidence/Explain | How sure? Why? | SHAP, Calibration |
| 7. Persistence | Remember everything | SQLite |
| 8. API | Frontend/backend contract | FastAPI |
| 9. Frontend | What the user sees | Next.js |
| 10. MLOps | Track and reproduce everything | MLflow, Docker, GitHub Actions |

---

## Cheat Sheet 3: One-Page Technology Summary

| Category | Technologies |
|---|---|
| Language | Python, TypeScript |
| Computer Vision | OpenCV |
| OCR | Tesseract (PaddleOCR deferred) |
| Classical ML | XGBoost, scikit-learn |
| Deep Learning | PyTorch, ResNet-18 |
| Backend | FastAPI |
| Frontend | Next.js |
| Database | SQLite (Postgres-ready) |
| Vector DB | ChromaDB |
| Experiment Tracking | MLflow |
| Containerization | Docker (planned) |
| CI/CD | GitHub Actions (planned) |
| Data Source | Hugging Face, RVL-CDIP dataset |

---

## Cheat Sheet 4: One-Page ML Pipeline Summary

```
Raw Image
   -> Deskew, denoise, contrast fix (OpenCV)
   -> Quality gate: pass or reject
   -> OCR: extract text + word positions (Tesseract)
   -> Feature engineering: turn image + text into numbers
   -> Model: XGBoost (classical) or ResNet-18 (deep learning)
   -> Prediction + confidence score
   -> Calibration: is the confidence trustworthy?
   -> Auto-approve (high confidence) OR human review (low confidence)
```

**Key metrics tracked:** Accuracy, Precision, Recall, F1 (macro-averaged), ROC-AUC, Confusion Matrix, Training Time, Inference Time.

---

## Cheat Sheet 5: One-Page Computer Vision Summary

| Technique | What It Does | Why We Use It |
|---|---|---|
| Deskewing | Straightens a tilted image | Text is easier to read/OCR when horizontal |
| Denoising | Removes visual "grain" | Cleaner input for every later step |
| Contrast Normalization (CLAHE) | Balances light/dark areas | Handles uneven lighting in real scans |
| Blur Detection (Laplacian Variance) | Measures sharpness | Flags unreadable images before wasting compute |
| Resolution Check | Measures pixel dimensions | Flags images too small to contain readable detail |

---

## Cheat Sheet 6: One-Page Deep Learning Summary

| Concept | One-Line Meaning |
|---|---|
| Neural Network | A model made of connected layers that learns patterns from data |
| CNN | A neural network type specialized for images, using local pattern filters |
| ResNet | A CNN family using "skip connections" to train very deep networks successfully |
| Transfer Learning | Reusing a model already trained on a huge general dataset |
| Fine-Tuning | Continuing to train a pretrained model on your specific, smaller dataset |
| Frozen Backbone | Keeping most of a pretrained model unchanged, only training the final layer |
| Data Augmentation | Artificially creating more training variety through small image modifications |

---

## Cheat Sheet 7: One-Page OCR Summary

| Term | Meaning |
|---|---|
| OCR | Converting a picture of text into machine-readable text |
| Bounding Box | The rectangle marking exactly where a word sits on the page |
| Word Confidence | The OCR engine's own self-reported certainty about a word (can be unreliable!) |
| Proxy Metrics | Indirect measurements (word count, confidence, speed) used when true accuracy can't be measured directly |
| Real Finding From This Project | Tesseract's confidence score did NOT reliably drop on harder documents, even though word count did |

---

## What Should I Remember From This Section?

These cheat sheets are meant for fast, repeated review—come back to them before an interview or whenever you need a quick refresher, rather than re-reading the full handbook every time.
# Section 9: A-Z Glossary

Every AI/ML and technical term used anywhere in this handbook, in one place, for fast lookup. Each entry gives the full form (if it's an abbreviation), a simple one-line meaning, and where it shows up in this project.

---

**API (Application Programming Interface)**
A defined set of rules for how two pieces of software talk to each other. *Where used:* Layer 8—the contract between our Next.js frontend and FastAPI backend.

**Augmentation**—see *Data Augmentation*.

**Auto-Approve**
When the system is confident enough to accept a document's extracted data without human review. *Where used:* The routing decision at the end of the pipeline (Layer 6/8), based on calibrated confidence thresholds.

**Bounding Box**
A rectangle marking exactly where something (like a word) is located in an image. *Where used:* OCR output (Layer 3)—every extracted word comes with its position.

**Brier Score**
A metric combining calibration and sharpness into one number, measuring how good a model's confidence scores really are. *Where used:* Planned for Sprint 5, alongside ECE.

**CI/CD (Continuous Integration / Continuous Deployment)**
Automatically testing and deploying code changes rather than doing it manually. *Where used:* Planned for Sprint 8 via GitHub Actions.

**Calibration**—see *Confidence Calibration*.

**ChromaDB**
A specific vector database product used in this project. *Where used:* Layer 5 (duplicate document detection) and planned Layer 5/11+ (RAG retrieval).

**Classical Machine Learning**
Machine Learning using hand-designed input measurements, as opposed to Deep Learning's raw-pixel learning. *Where used:* Our XGBoost model (Sprints 1-2).

**Classification**
The task of sorting something into one of several known categories. *Where used:* Layer 4—determining whether a document is a letter, invoice, memo, etc.

**CNN (Convolutional Neural Network)**
A neural network architecture specialized for images, using local pattern-detecting filters. *Where used:* ResNet-18 (Sprint 3) is a type of CNN.

**Confidence Calibration**
Ensuring a model's stated confidence actually matches real-world accuracy. *Where used:* Central design principle of Layer 6; formal work planned for Sprint 5.

**Confidence Score**
A number representing how sure a model is about a particular prediction. *Where used:* Attached to every classification and every extracted field.

**Confusion Matrix**
A table showing exactly which categories a classification model confuses with which others. *Where used:* Logged for every model training experiment via MLflow.

**CPU (Central Processing Unit)**
The general-purpose "brain" chip in a computer. *Where used:* Sprint 3's ResNet-18 training runs on CPU, since no dedicated GPU is available on the development machine.

**CUDA**
NVIDIA's technology for accelerating computation on their graphics cards (GPUs). *Where used:* Not usable in this project—the development machine has no NVIDIA GPU.

**Data Augmentation**
Artificially creating more training examples through small, realistic modifications (rotation, cropping, brightness changes). *Where used:* Not yet implemented; a natural future improvement for Sprint 3's ResNet training.

**Database**
Organized, permanent storage for structured data. *Where used:* Layer 7, currently SQLite, designed to grow into PostgreSQL.

**Deep Learning**
A subcategory of Machine Learning using neural networks that learn complex patterns directly from raw data. *Where used:* Layer 4's ResNet-18 model (Sprint 3).

**Denoising**
Removing visual "grain" or speckling from an image. *Where used:* Layer 2 (Preprocessing), via OpenCV.

**Deskewing**
Straightening a tilted/rotated image. *Where used:* Layer 2 (Preprocessing).

**Docker**
A tool for packaging an application so it runs identically on any computer. *Where used:* Planned for Sprint 8.

**ECE (Expected Calibration Error)**
A single number summarizing how far a model's confidence scores are from being truly calibrated. *Where used:* Planned metric for Sprint 5, target of 0.05 or lower.

**EDA (Exploratory Data Analysis)**
Carefully examining your actual data before building models on top of it. *Where used:* Sprint 2's `run_eda.py`, which caught two real quality-threshold miscalibrations.

**Embedding**
A list of numbers representing the "meaning" of something (text, image), such that similar things have similar numbers. *Where used:* Planned for the vector database (ChromaDB) and any future RAG feature.

**Ensemble**
Combining multiple models together, where the combination often performs better than any single model alone. *Where used:* Conceptually describes how XGBoost's many small decision trees work together.

**F1 Score**
A single metric balancing Precision and Recall together. *Where used:* Tracked (macro-averaged) for every classification experiment.

**FastAPI**
A modern Python framework for building web APIs. *Where used:* Layer 8, planned fully for Sprint 6.

**Feature Engineering**
The process of turning raw data (like an image) into structured, numeric measurements a model can use as input. *Where used:* Between OCR/preprocessing and the classical ML model (Sprint 1-2), e.g. blur variance, ink density, OCR word count.

**Fine-Tuning**
Continuing to train an already-pretrained model on your own, smaller, specific dataset. *Where used:* Sprint 3's entire ResNet-18 approach.

**Frozen Backbone**
Keeping most of a pretrained neural network's learned weights unchanged during fine-tuning, training only the final layer. *Where used:* Sprint 3's default ResNet-18 training strategy, chosen for CPU-training efficiency.

**GitHub Actions**
A tool for automatically running tests/checks whenever code changes. *Where used:* Planned for Sprint 8.

**GPU (Graphics Processing Unit)**
A specialized chip, originally for rendering graphics, that's also very good at the kind of parallel math used in deep learning. *Where used:* Not available (no NVIDIA GPU) on this project's development machine—a real, documented hardware constraint shaping Sprint 3's design.

**Ground Truth**
The actual, correct, verified answer for a piece of data, used to check a model's predictions. *Where used:* RVL-CDIP provides ground-truth document-type labels; it does NOT provide ground-truth OCR transcripts, which is why Sprint 2's OCR benchmark used proxy metrics instead of true accuracy.

**Human-in-the-Loop**
A system design where AI handles most cases automatically but routes uncertain cases to a human. *Where used:* The central safety design of the entire project.

**Hugging Face**
A company/platform hosting AI models and datasets. *Where used:* Sprint 2's RVL-CDIP dataset acquisition.

**Hyperparameters**
Settings that control how a model trains (like how many decision trees XGBoost builds, or the learning rate for ResNet-18), chosen before training starts, as opposed to values the model learns during training. *Where used:* Documented per experiment in `base.yaml` and MLflow.

**IDP (Intelligent Document Processing)**
The overall category of AI system that reads, classifies, and extracts data from documents. *Where used:* The name for this entire project's category of product.

**Ingestion**
Accepting and safely storing an uploaded file. *Where used:* Layer 1.

**Inference**
The act of a trained model making a prediction on new data (as opposed to training, when it's learning). *Where used:* Measured as "inference time" for every model—e.g., the classifier's inference time is tiny (0.05ms/sample) but genuinely dominated by the much slower OCR step (0.56s/image) in real end-to-end latency.

**JSON (JavaScript Object Notation)**
A simple, standard text format for structured data. *Where used:* API request/response format (Layer 8).

**Label**
The correct category or answer for a piece of training data. *Where used:* Document type labels (from RVL-CDIP) used to train our classifiers.

**Label Encoding**
Converting text category names (like "invoice") into numbers a model can work with. *Where used:* Via scikit-learn's LabelEncoder, in both the XGBoost and ResNet-18 training pipelines.

**LayoutLM**
An AI model that jointly understands document text, its position, and (in some versions) visual appearance. *Where used:* Planned for Sprint 4's field extraction.

**LLM (Large Language Model)**
A large AI model trained on huge amounts of text, capable of understanding and generating human language. *Where used:* Planned stretch feature (Sprint 11+) for document Q&A.

**Loss Function**
A mathematical measurement of how wrong a model's predictions are during training, which the training process tries to minimize. *Where used:* Cross-entropy loss, used in ResNet-18 training (Sprint 3).

**Macro-Averaging**
Calculating a metric separately for each class and then averaging those, treating every class equally regardless of how many examples it has. *Where used:* Our Precision/Recall/F1 metrics are macro-averaged across all 16 document classes.

**Manifest**
A structured file (in this project, a CSV) listing every data file's path and its label. *Where used:* `manifest.csv`, generated during dataset acquisition, used by the sampler for stratified sampling.

**MLflow**
A tool for tracking Machine Learning experiments—settings, metrics, and saved models. *Where used:* Every model training run in this project.

**MLOps (Machine Learning Operations)**
The discipline of reliably building, tracking, deploying, and monitoring ML systems. *Where used:* Layer 10; MLflow already in use, Docker/GitHub Actions planned.

**MVP (Minimum Viable Product)**
The smallest version of a product that's still genuinely useful. *Where used:* Defined during Sprint 0, split into Must Have / Should Have / Nice to Have.

**Neural Network**
A model made of connected layers of simple mathematical units, loosely inspired by brain cell connections, capable of learning complex patterns from data. *Where used:* The general category ResNet-18 belongs to.

**Next.js**
A popular framework for building web application frontends. *Where used:* Layer 9, planned for Sprint 7.

**OCR (Optical Character Recognition)**
Technology that converts images of text into machine-readable text. *Where used:* Layer 3, via Tesseract.

**OpenCV (Open Source Computer Vision Library)**
A widely-used toolkit for classical image processing. *Where used:* Layers 2 and 2.5.

**Overfitting**
When a model learns the training data too specifically (including its noise/quirks) rather than learning generalizable patterns, causing it to perform worse on new, unseen data. *Where used:* A risk Data Augmentation and Frozen Backbone strategies both help guard against in Sprint 3.

**PaddleOCR**
A deep-learning-based OCR engine considered but deferred in this project due to a software compatibility issue. *Where used:* Not currently used; architecturally supported for future addition (Sprint 2 design).

**Persistence**
Permanently and reliably storing data. *Where used:* Layer 7.

**Pipeline**
The full sequence of processing steps a piece of data flows through. *Where used:* The entire document journey described in Section 1's flow diagram.

**Precision**
Of everything a model predicted as a certain category, how much actually was that category. *Where used:* Tracked (macro-averaged) for every classification model.

**Preprocessing**
Cleaning/preparing raw data before the main processing steps. *Where used:* Layer 2 (image cleanup).

**Pretrained Model**
A model that has already been trained on a large, general dataset before being adapted to a specific new task. *Where used:* ResNet-18's ImageNet-pretrained starting weights (Sprint 3).

**Proxy Metric**
An indirect measurement used to estimate something that can't be measured directly. *Where used:* Sprint 2's OCR benchmark (word count, confidence, timing) as a proxy for true OCR accuracy, since ground-truth transcripts don't exist for RVL-CDIP.

**Pydantic**
A Python library for validating that data/settings match an expected structure. *Where used:* The project's configuration system (Sprint 1).

**PyTorch**
A deep learning framework. *Where used:* Sprint 3's ResNet-18 training.

**Queue**
An ordered waiting list for items to be processed. *Where used:* The job queue (Layer 1) for documents being processed, and the human review queue (planned frontend feature).

**RAG (Retrieval-Augmented Generation)**
Giving an LLM specific, retrieved context before asking it a question, rather than relying purely on its memorized training knowledge. *Where used:* Planned stretch feature (Sprint 11+).

**Random Forest**
A classical ML technique related to XGBoost, using many decision trees. *Where used:* Mentioned as an alternative to XGBoost, not used directly.

**Recall**
Of everything that actually was a certain category, how much a model correctly identified. *Where used:* Tracked (macro-averaged) for every classification model.

**Regression Test**
A test written specifically to make sure a previously-fixed bug doesn't come back. *Where used:* Added throughout Sprint 1's engineering review after each bug fix.

**ResNet (Residual Network)**
A CNN architecture family using skip connections to train very deep networks successfully. *Where used:* ResNet-18, our Sprint 3 deep learning model.

**REST (Representational State Transfer)**
A common style/standard for designing web APIs. *Where used:* Our FastAPI backend's API design style.

**ROC-AUC (Receiver Operating Characteristic—Area Under the Curve)**
A threshold-independent metric of how well a model distinguishes between classes. *Where used:* Part of Sprint 3's full model comparison.

**RVL-CDIP**
The real, public dataset of 320,000 scanned documents across 16 categories used throughout this project starting in Sprint 2.

**Sampling (Stratified Sampling)**
Selecting a smaller subset of data while preserving the original proportions of each category. *Where used:* Every experiment's dataset sampling, ensuring all 16 document classes are proportionally represented.

**scikit-learn**
A Python library of classical ML tools and utilities. *Where used:* Label encoding, metrics, and data splitting throughout the project.

**Seed (Random Seed)**
A starting number for a random process that makes the "randomness" reproducible—the same seed always produces the same result. *Where used:* Every sampling and training step in this project uses a fixed seed (42) for reproducibility.

**SHAP**
A technique for explaining individual predictions from a classical ML model. *Where used:* Planned for Sprint 5, paired with the XGBoost classifier.

**Skip Connection**
A shortcut in a neural network that lets information bypass some layers, helping very deep networks train successfully. *Where used:* The key architectural feature of ResNet.

**SQLite**
A lightweight, file-based database. *Where used:* Layer 7's current database choice, and also the current MLflow tracking backend.

**Straight-Through-Processing (STP) Rate**
The percentage of documents handled with zero human touch. *Where used:* A key planned business metric for the Sprint 9 analytics dashboard.

**Tesseract**
An open-source OCR engine. *Where used:* Layer 3, selected after Sprint 2's benchmark.

**TypeScript**
A version of JavaScript with strict type-checking. *Where used:* The frontend (Layer 9), planned for Sprint 7.

**Temperature Scaling**
A simple technique for fixing miscalibrated confidence scores using one learned adjustment number. *Where used:* Planned calibration method for Sprint 5.

**Training**
The process of a model learning patterns from example data. *Where used:* Every model in this project (XGBoost, ResNet-18) goes through a training process before it can make predictions.

**Transfer Learning**
Reusing knowledge from a model already trained on a large, general dataset for a new, specific task. *Where used:* The foundation of Sprint 3's entire ResNet-18 approach.

**Validation Set**
A portion of data held aside from training, used to check how well a model performs on data it hasn't directly learned from. *Where used:* Every experiment's 70/15/15 train/validation/test split.

**Vector Database**
A database specialized for storing and searching embeddings (number-lists representing meaning). *Where used:* ChromaDB, for duplicate detection (Layer 5).

**ViT (Vision Transformer)**
A newer neural network architecture for images, adapted from language-model Transformer technology. *Where used:* Considered but not chosen for Sprint 3, due to typically needing more training data than a CNN to show its advantage.

**XGBoost (eXtreme Gradient Boosting)**
A powerful classical ML algorithm building many small decision trees sequentially. *Where used:* Our Sprint 1-2 classical ML classifier.

**YAML**
A human-friendly text format, often used for configuration files. *Where used:* `base.yaml`, the project's master settings file.

---

## What Should I Remember From This Section?

This glossary is meant to be a lookup tool, not something to memorize front-to-back. Whenever you hit an unfamiliar term anywhere else in this handbook (or in a real interview), come back here first.
# Section 10: Final Recap

If you only ever read one section of this handbook again, make it this one. It ties everything together.

---

## What This Application Does

This project is an **Intelligent Document Processing (IDP)** platform. In one sentence: it looks at a document—a scanned invoice, form, letter, or similar—and automatically figures out what type of document it is and pulls out the important structured information, flagging anything it's not confident about for a human to check, rather than trying to be perfect entirely on its own.

## Why We Built It

Companies process huge volumes of documents by hand today, which is slow, expensive, and inconsistent. Automating this saves real money and time, while a deliberate **human-in-the-loop** design keeps a safety net in place for regulated, high-stakes decisions—the system doesn't try to remove humans entirely, it tries to know exactly when to ask for help.

## How It Works, In One Diagram

```
Upload -> Clean Image (OpenCV) -> Quality Check -> Read Text (OCR)
   -> Classify + Extract (XGBoost / ResNet-18) -> Validate
   -> Calibrated Confidence Score
   -> Auto-Approve (confident) OR Human Review (uncertain)
   -> Store + Export
```

Every technology introduced in this handbook exists to make exactly one box in this diagram work correctly. Nothing was added because it's trendy—each choice traces back to a specific, real need.

## Every Sprint, In One Line Each

| Sprint | One-Line Summary |
|---|---|
| 0 | Designed the entire product before writing any code |
| 1 | Built and validated the pipeline's mechanics using fake data; caught a critical wiring bug |
| 2 | Replaced fake data with 320,000 real documents; discovered real threshold miscalibrations; integrated OCR, improving accuracy from 32.5% to 45.4% |
| 3 | Built a deep learning (ResNet-18) classifier that beat the classical baseline (49.7% vs 45.4% accuracy), at real, stated training/inference cost |
| 4 | Started field extraction (vendor/date/address/total); rule-based baseline complete, including a real 0%-to-1.4% debugging case study on address extraction; LayoutLM comparison pending |
| 5+ | Planned: calibration, a real backend and frontend, MLOps hardening, analytics, deployment, and an optional LLM Q&A feature |

## Every Major Technology, In One Line Each

- **Python, TypeScript**—the languages everything is written in
- **OpenCV**—cleans and quality-checks images before anything else touches them
- **Tesseract (OCR)**—turns pictures of text into real, readable text
- **XGBoost**—our classical Machine Learning baseline classifier
- **PyTorch + ResNet-18**—our Deep Learning classifier, using Transfer Learning from ImageNet
- **FastAPI, Next.js**—the (planned) real backend API and frontend interface
- **MLflow**—tracks every experiment so nothing is ever lost or forgotten
- **SHAP, Calibration (ECE, Temperature Scaling)**—(planned) making sure the system's confidence can genuinely be trusted
- **Docker, GitHub Actions**—(planned) making the whole system reliably reproducible

## Every Core ML/DL/CV Concept, In One Line Each

- **Machine Learning**—learning patterns from labeled examples instead of hand-written rules
- **Deep Learning**—a powerful subset of ML using neural networks that learn directly from raw data
- **Classification**—sorting something into a known category
- **Feature Engineering**—turning raw data into structured, numeric measurements a model can use
- **Transfer Learning / Fine-Tuning**—reusing a model already trained on huge general data, adapting it to your specific task
- **Confidence Calibration**—making sure a model's stated confidence actually matches its real accuracy
- **Explainability (SHAP)**—being able to say *why* a model made a particular decision

## The Most Important Abbreviations, All In One Place

| Abbreviation | Full Form |
|---|---|
| IDP | Intelligent Document Processing |
| OCR | Optical Character Recognition |
| ML | Machine Learning |
| DL | Deep Learning |
| CNN | Convolutional Neural Network |
| ViT | Vision Transformer |
| API | Application Programming Interface |
| MVP | Minimum Viable Product |
| EDA | Exploratory Data Analysis |
| ECE | Expected Calibration Error |
| SHAP | SHapley Additive exPlanations |
| MLOps | Machine Learning Operations |
| RAG | Retrieval-Augmented Generation |
| LLM | Large Language Model |
| STP | Straight-Through-Processing |

## The Complete Architecture, One More Time

```
Ingestion -> Preprocessing -> Quality Gate -> OCR
   -> Classification/Extraction -> Validation
   -> Confidence & Explainability -> Persistence
   -> API -> Frontend
   (MLOps running underneath everything, always)
```

## The Complete Roadmap, One More Time

**Built so far:** Product design (Sprint 0), pipeline foundations with real data and OCR (Sprints 1-2), a real classical-vs-deep-learning comparison (Sprint 3, complete — deep learning won on accuracy at real, stated cost), and the start of field extraction (Sprint 4, rule-based baseline complete with a real debugging case study; LayoutLM comparison pending).

**Still to come:** Finishing field extraction with LayoutLM (Sprint 4), trustworthy confidence and explainability (Sprint 5), the real backend and frontend (Sprints 6-7), production hardening (Sprint 8), analytics and richer extraction (Sprint 9), going live (Sprint 10), and an optional AI Q&A feature (Sprint 11+).

---

## The Big Lessons Worth Carrying Forward

If you remember nothing else from this entire handbook, remember these five things—they're not just facts about this project, they're genuinely transferable engineering habits:

1. **Test your pipeline's plumbing separately from your model's performance.** Using fake data in Sprint 1 wasn't a shortcut—it was a deliberate way to isolate "does my code work" from "is my model good," which made both questions much easier to answer correctly.

2. **A test passing for one piece of code doesn't prove it's wired into the whole system correctly.** The Document Quality Assessment bug in Sprint 1 is the best example of this in the whole project—always verify the assembled system, not just its parts.

3. **Always check your assumptions against real data.** Sprint 2's quality-threshold bugs only became visible once real documents were tested—formulas and rules that sound reasonable can still be measuring the wrong thing entirely.

4. **A signal being unreliable for one purpose doesn't mean it's useless for another.** Tesseract's confidence score was a bad *quality* signal but still a useful *classification* feature—these are genuinely different questions, and conflating them leads to bad decisions.

5. **Sometimes the right engineering decision is "not now, but the door stays open."** The PaddleOCR situation in Sprint 2 wasn't a failure—it was a documented, reasoned trade-off, with the architecture deliberately built so the decision could be revisited later without a rewrite.

6. **A suspiciously extreme result—an exact 0%, or an exact 100%—is itself a piece of evidence, not just "a bad number."** Sprint 4's address-extraction bug produced an exact 0% across 361 real receipts, and the right response was to inspect real predicted-vs-ground-truth pairs before proposing any fix—not to guess. That evidence immediately ruled out OCR quality, dataset labeling, and scoring logic as causes, pointing directly at the real bug (a single-line prediction that could never match a multi-line ground truth). Guessing first would have risked "fixing" the wrong layer entirely.

---

## You've Reached the End

If you've read this whole handbook, you now understand: what this project does and why, its complete architecture, every sprint built so far and every sprint still to come, every major technology and why it was chosen, the core Machine Learning, Deep Learning, and Computer Vision concepts underlying it all, and how to talk about all of this clearly and confidently—including the real mistakes made and fixed along the way, which are often the most valuable learning of all.

Good luck, and come back to this handbook any time you need a refresher.
