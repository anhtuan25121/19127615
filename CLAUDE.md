# Project Instructions

## Project
- Course: CSC14004 - Data Mining and Applications.
- Project: Individual Data Preprocessing Project.
- Student: Nguyễn Anh Tuấn.
- Student ID: 19127615.
- Part A: Time Series Preprocessing.
- Part B: Image Data Preprocessing.
- Deliverable: One public Jupyter Book hosted on GitHub Pages.
- Primary goal: Meet the instructor's rubric while keeping all code easy to understand and defend in an oral examination.

## Sources of Truth
- Instructor requirements: docs/REQUIREMENTS.md.
- Approved architecture: docs/PROJECT_PLAN.md.
- Current tasks: docs/TASKS.md.
- Current progress: docs/PROGRESS.md.
- Technical decisions: docs/DECISIONS.md.
- Read only the relevant sections for the current task.
- Never silently change or omit instructor requirements.

## Technical Rules
- Use Python 3.11 unless an approved dependency requires otherwise.
- Prefer simple functions, readable names, and standard libraries.
- Avoid unnecessary classes, frameworks, abstractions, and dependencies.
- Prefer CPU-compatible implementations.
- Use relative paths and pathlib.
- Use a fixed random seed of 42 where applicable.
- Pin verified dependency versions.
- Keep raw datasets and large generated artifacts out of Git.
- Dataset preparation must be reproducible from book notebooks.

## Academic Requirements
- Every preprocessing technique must include theory, mathematical formulas when applicable, executable code, actual results, and Vietnamese discussion.
- Keep English technical terminology alongside Vietnamese explanations.
- Store numerical results in Python variables and print them.
- Never fabricate metrics, p-values, plots, citations, or experiment results.
- Clearly distinguish smoke-test results from final experiments.
- Explain assumptions, limitations, and statistical interpretation.
- Prevent data leakage.
- Fit preprocessing only on appropriate training data.
- Use chronological splits for time series forecasting.
- Apply image augmentation only to training data.
- Keep duplicate or near-duplicate images out of different splits.

## Time Series Decisions
- Use a public multivariate daily weather dataset covering at least two years.
- Exact dataset requires verification before implementation.
- Compare all required interpolation and stationarity methods.
- Use STL residual thresholding instead of a 1D autoencoder.
- Use Random Forest Regressor for one-step-ahead forecasting.
- Include Granger causality analysis.
- Never use future information when generating forecasting features.

## Image Decisions
- Use a verified public plant disease dataset.
- Require at least five classes and 5,000 images.
- Use resize dimensions 32, 64, and 128 unless otherwise approved.
- Compare RGB, Grayscale, HSV, and LAB.
- Implement all required normalization and augmentation methods.
- Use Logistic Regression as the primary ablation classifier.
- Include PCA, t-SNE, SSIM, PSNR, pHash, KS tests, and required quantitative comparisons.
- Include advanced PCA and edge analysis when feasible.

## Workflow
1. Read the current task and relevant requirements.
2. Identify the minimal files needed.
3. Implement only the requested scope.
4. Run targeted tests or a notebook smoke test.
5. Fix verified errors without suppressing failures.
6. Record actual results and remaining blockers.
7. Update docs/PROGRESS.md.
8. Stop after completing the assigned task.

## Writing Style
Applies to notebooks, README.md, book/index.md, docs, chart titles and all new content.
- Use the short hyphen (-). Never use em dashes or en dashes (Unicode U+2014, U+2013).
- Write natural, concise Vietnamese, as a university student writing a technical report.
- No elaborate wording, repeated explanations, or generic introductory and concluding sentences.
- Keep technical terminology, mathematical notation, formulas, citations, experimental results and statistical interpretations intact.
- Style edits must not change command-line arguments, Python operators, URLs, dataset identifiers or functional code.

## Context and Token Efficiency
- Do not scan the entire repository unnecessarily.
- Do not read raw datasets, binary images, PDFs, or generated HTML as text.
- Read specific functions or notebook cells instead of entire large files.
- Limit terminal output to relevant summaries and errors.
- Do not repeat source code already written to disk in chat.
- Do not regenerate unrelated files.
- Avoid parallel agents unless explicitly requested.
- Return concise implementation summaries.

## Safety and Git
- Never delete unrelated files.
- Never modify secrets or credentials.
- Do not install unapproved dependencies.
- Do not commit or push without explicit permission.
- Do not rewrite Git history.
- Stop and report if tests fail or requirements conflict.

## Completion Summary
After each task, report:
- Files created or modified.
- Verification commands executed.
- Actual results.
- Rubric items covered.
- Remaining issues.
- Three short oral-defense questions with answers.

Use Vietnamese for explanations. Keep the chat summary concise.