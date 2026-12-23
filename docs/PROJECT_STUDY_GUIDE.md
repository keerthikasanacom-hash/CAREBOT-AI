# 🎓 CareBot AI — Study & Explanation Guide

**Purpose:** help *you* understand and confidently explain the project in a
presentation, viva or interview. It is the "learn it and say it out loud"
companion to `PROJECT_DOCUMENTATION.md`, which is the full reference.

How to use it: read a section, then **close it and explain it in your own
words**. If you can do that, you know it.

---

## 1. The 30-Second Pitch (memorize this)

> "CareBot AI is a full-stack web app that gives *preliminary* health guidance.
> A user enters a few symptoms, and a **deep learning model** trained on 1.3
> million simulated patients ranks 61 possible conditions, with a confidence,
> a risk level and clear next steps. A **chatbot** lets you describe symptoms
> in plain English, then asks the most informative yes/no questions to narrow
> things down. A **CNN** analyses skin photos, and a **hospital locator** finds
> real nearby hospitals for the right specialty using OpenStreetMap. It's built
> with **React** and **FastAPI**. It's an **educational project**, and it says
> clearly throughout that it is not a diagnosis."

**The 2-minute version:** expand each sentence with *one* "why". For example:
"I trained on partial symptom lists because real users only type 2–5
symptoms, and a model trained on full records drops from about 99% to about
66% on short input."

---

## 2. Explain Each Part in Plain Words

### The big idea (say this first)
"It's a **client–server** app. The **frontend** (what the user sees) talks to
the **backend** (the brain) over a web API. The backend runs the trained
models and returns answers as JSON."

### Frontend: "the face"
"The interface is **React**, built from reusable **components**, such as the
guidance card, the hospital results and the risk badge. **Vite** makes
development fast, **Tailwind** handles styling, and **Axios** sends requests
with the login token attached automatically."

### Backend: "the brain"
"The backend is **FastAPI** in Python. It's fast, it **validates data
automatically** and it **generates API docs**. **Routers** handle web requests
and call **services**, which contain the logic."

### The symptom model: "the prediction engine"
"Symptoms become a row of 277 zeros and ones. Age and sex are added if the
user gives them. A **residual neural network (MLP)** outputs a probability for
each of the 61 conditions, and I show the **top 3**. I trained it in
**PyTorch**, but the server runs it in plain **NumPy**, so the backend doesn't
need PyTorch."

### The chatbot: "the interviewer"
"It pulls symptoms out of your sentence, including ones you deny, like 'no
cough'. Then it asks the question that would **reduce uncertainty the most**,
the way a doctor asks the most useful next question. It stops when it's
confident, when an emergency looks likely, or after 8 questions."

### The skin CNN: "the eyes"
"It's a **ConvNeXt-Tiny** network, pretrained on ImageNet and fine-tuned on
**SCIN**, Google's dataset of real phone photos labelled by dermatologists. It
recognises 8 groups of common skin conditions. It runs from an **ONNX** file,
so it needs no deep learning framework on the server."

### Hospitals: "the map"
"It searches **OpenStreetMap** for real hospitals near your city or your
location. They're ranked by the specialty your result needs, for example ENT
for sinusitis, or emergency departments first for something serious."

### Database and security
"**SQLAlchemy** talks to **SQLite** in development and can switch to
**PostgreSQL** in production. Login uses **JWT tokens**, and passwords are
**bcrypt-hashed**."

---

## 3. Concept Primers (understand these, because you'll be asked)

### 🧠 What is a residual MLP?
- An **MLP** (multi-layer perceptron) is a stack of layers. Each one multiplies
  its input by learned weights and applies a non-linearity (GELU).
- **Residual** means each block *adds* its output to its input (a "skip
  connection"). That makes deeper networks easier to train, because each
  block only learns a correction.
- **LayerNorm** keeps the numbers in a stable range.
- Mine has 3 blocks, a width of 512 and about 3.3 M parameters.

### 🎲 Why train on *partial* symptom lists?
- Each simulated patient has about 11 findings, but users type 2–5.
- A model trained only on complete records scores about 99% on complete
  records and about 66% on short lists. It learned to expect everything.
- So during every epoch I show each patient with a **new random subset** of
  1–8 symptoms. This is called **data augmentation**.

### 🌡️ What is temperature calibration?
- A network can be over- or under-confident. I divide its scores by a
  constant **T** (fitted on validation data) before softmax, so "80%" really
  means right about 80% of the time.
- This is measured by **ECE** (expected calibration error). Mine is about
  0.005, which is very low.

### 📉 What is information gain?
- **Entropy** measures how uncertain we are across the 61 conditions.
- For each possible question, I compute the expected entropy *after* hearing
  yes or no, weighted by how likely each answer is.
- **Information gain** = entropy now − expected entropy after. I ask the
  question with the highest gain.
- **Analogy:** in "20 Questions", you ask whatever splits the possibilities
  best.

### 🧮 Bayes' rule in the chatbot
- The MLP scores the symptoms you *have*. For each symptom you *deny*, I
  multiply each condition's probability by (1 − how often that condition has
  the symptom), then normalise.
- These frequencies are clipped (0.08–0.92), so one wrong answer can't rule a
  condition out completely.

### 🖼️ What is transfer learning (the CNN)?
- ConvNeXt already learned general visual features (edges, textures, shapes)
  from millions of ImageNet photos. I **fine-tune** it on about 4,500 skin
  photos instead of training from scratch, which would need far more data.

### 🎯 Top-1 vs top-3 accuracy
- **Top-1** means the best guess is right. **Top-3** means the right answer is
  among the three shown.
- The app shows 3, so top-3 matches the product.

### ❓ The "doesn't fit" warning
- A classifier *always* picks one of its known conditions. If your symptoms
  are rare in all of the top 3 (each one under 3% of patients), CareBot warns
  that it may be something it doesn't know.

### 🔐 What is JWT?
- **JSON Web Token**: a signed token proving you're logged in. It is
  **stateless**, because the server only checks the signature.

---

## 4. Anticipated Questions & Model Answers (Viva / Interview)

**Q: Why a neural network and not Random Forest or logistic regression?**
> "I started with a Random Forest on a small synthetic dataset, then moved to
> DDXPlus with 1.3 million patients. With that much data, a neural network
> pays off. I compared it with logistic regression on the identical test
> inputs. The MLP was more accurate on short inputs (78.8% vs 78.1% top-1), it
> can use age and sex (79.8%), and it's better calibrated. The gain is
> modest, and I say so. Logistic regression is kept as the fallback."

**Q: Is 99% accuracy real?**
> "99.4% is on *complete* simulated patient records, which is optimistic. The
> number I quote is the realistic one: **2–5 symptoms gives 78.8% top-1 and
> 93.8% top-3**. And it's all simulated data, so it's not a clinical claim."

**Q: Where does the data come from?**
> "**DDXPlus**, a NeurIPS 2022 benchmark of synthetic patients built from a
> medical knowledge base, covering 49 conditions. It has no dengue, malaria,
> migraine or UTI, so I added 12 conditions the same way DDXPlus was built: I
> wrote per-symptom frequencies from WHO, CDC and NHS sources and sampled
> patients from them. Those frequencies are my estimates, and I'm open about
> that."

**Q: How does the chatbot decide what to ask?**
> "It keeps a probability over all 61 conditions and asks the yes/no question
> with the highest **expected information gain**. In a simulation with 1,000
> held-out patients who open with just one symptom, it reaches **85.9% top-1
> and 95.8% top-3 after about 4.5 questions**. That compares with 28.8% from
> the opening symptom alone, and 39.1% when asking random questions."

**Q: Is it ChatGPT?**
> "No. It's fully offline: keyword extraction plus a probabilistic question
> engine. That makes it free, private and deterministic, and it can't
> hallucinate advice. It's also measurable, which an LLM conversation is
> hard to be."

**Q: How do you handle negation?**
> "I split the text into clauses on punctuation and look up to 5 words before
> each symptom for cues like 'no', 'not' or 'don't'. Words like 'but' or 'and'
> end the negation's reach. So 'fever but no cough' records fever as present
> and cough as **denied**, and the denial is used as evidence."

**Q: How good is the skin model?**
> "It's honest but modest: **45.7% top-1 and 84.8% top-3 per case** across 8
> classes, on real phone photos. Eczema is recognised best, at 65% recall.
> Insect bites and tinea are the hardest. Skin photos vary with lighting and
> skin tone, and many conditions look alike. That's why I show the top 3, add
> quality warnings and say it's not a diagnosis."

**Q: Why ONNX / NumPy instead of running PyTorch on the server?**
> "PyTorch is a heavy dependency, roughly a gigabyte. I train with it, then
> export: the MLP weights go to NumPy and the CNN goes to ONNX. The backend
> stays small and runs on any CPU."

**Q: How is the risk level decided?**
> "It starts from the top condition's severity. If any High-severity condition
> in the top 3 is at least 25% likely, the risk becomes High. A 30% chance of
> a heart attack matters more than a 60% chance of a cold."

**Q: Are the hospitals real?**
> "Yes. They come from OpenStreetMap through the Nominatim API, with no API
> key. I respect the usage policy: an identifying User-Agent, 1 request per
> second and a 1-hour cache. Phone numbers and websites are shown only when
> OSM has them, and nothing is made up."

**Q: What are the main limitations?**
> "It's educational, not medical. The training data is simulated. It covers
> 61 conditions. The skin model is modest. Hospital data depends on OSM
> coverage. And there's no unit test suite yet; quality is measured with
> evaluation scripts."

---

## 5. "Why Not X?" Quick Rebuttals (one-liners)

| If asked "why not…" | Say |
|---|---|
| …Random Forest? | "That was my first version. On 1.3 M patients the MLP is better on short inputs, uses age/sex and is calibrated." |
| …an LLM chatbot? | "It costs money, needs internet, can hallucinate and is hard to evaluate. Mine is offline and measured." |
| …PyTorch in the API? | "Too heavy. I export to NumPy and ONNX instead." |
| …Google Places? | "It needs a paid key. OpenStreetMap is free and real." |
| …training the CNN from scratch? | "About 4.5k images is far too few. Transfer learning reuses ImageNet features." |
| …Flask? | "No built-in validation, async or auto-docs." |
| …MongoDB? | "The data is relational (users ↔ predictions)." |

---

## 6. The Numbers to Remember

| Fact | Value |
|---|---|
| Conditions predicted | **61** (49 DDXPlus + 12 CareBot) |
| Features | **277** symptoms / risk factors + optional age & sex |
| Training patients | **1,265,602** (test: 165,729) |
| Model | Residual MLP, 3 blocks × 512, **3.3 M parameters** |
| Top-1 / top-3, 2–5 symptoms | **78.8% / 93.8%** (79.8% / 94.3% with age & sex) |
| Chatbot (1 opening symptom) | **85.9% / 95.8%** after **~4.5** questions |
| Fit warning | 1.0% false alarms, 17.1% detection |
| Skin CNN | ConvNeXt-Tiny, **8 classes**, **45.7% / 84.8%** per case |
| Skin images | 4,459 train / 695 val / 691 test |
| Specialties mapped | **17** |
| Database tables | **6** |

---

## 7. How to Give a Live Demo (script)

1. **Start it:** double-click the **CareBot** desktop shortcut.
2. **Register or log in.** Say: "Auth uses JWT and bcrypt."
3. **Disease Predictor:** pick fever, headache, joint pain and pain behind the
   eyes, and set the age. Say: "Top 3 with confidence, a risk level, urgency
   and do/avoid guidance, plus real hospitals for the right specialty."
4. **AI Assistant:** type *"I have a fever and a headache but no cough"*.
   Say: "It noted cough as denied, and now it asks the most informative
   question each time." Answer 3–5 questions.
5. **Image Detection:** upload a skin photo. Say: "The top 3 come from a CNN
   trained on dermatologist-labelled phone photos, and it warns when a photo
   is unclear."
6. **Hospital Locator:** use your location. Say: "Real OpenStreetMap data."
7. **Dashboard:** say "Every result is saved and charted."

End with: *"Throughout, the app is honest that it's preliminary guidance, not
a medical diagnosis."*

---

## 8. One-Paragraph Summary (for a report intro)

> CareBot AI is a full-stack, AI-powered healthcare assistant built with a
> React frontend and a FastAPI backend. Its core is a residual neural network
> trained on the DDXPlus benchmark, extended with 12 knowledge-based
> conditions, covering 61 conditions and 277 features in total. Thanks to
> partial-symptom augmentation it reaches 78.8% top-1 and 93.8% top-3 accuracy
> from only 2–5 symptoms, and its confidences are calibrated. An offline
> chatbot extracts symptoms and denials from free text, then asks the yes/no
> questions with the highest expected information gain, reaching 85.9% top-1
> in simulation after about 4.5 questions. A ConvNeXt-Tiny CNN fine-tuned on
> SCIN smartphone photos classifies 8 groups of skin conditions (84.8% top-3
> per case). Results come with curated guidance, an emergency-aware risk
> level, a warning when symptoms fit none of the predicted conditions, and
> real nearby hospitals from OpenStreetMap ranked by the specialty needed.
> Models are trained in PyTorch but served with NumPy and ONNX Runtime, which
> keeps the backend lightweight. The application consistently presents its
> output as preliminary guidance, not a medical diagnosis.

---

*Study tip: you truly understand a choice when you can say both **why you
picked it** and **why you rejected the alternative**. Section 5 is your cheat
sheet for that.*
