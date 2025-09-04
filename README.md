# imgocr_memory.py – Workflow & Setup Guide

## Overview
This project automates the extraction and structuring of information from scanned documents (images and PDFs) using Azure Document Intelligence OCR and Azure OpenAI GPT. It processes multi-page hire-purchase submissions, classifies and cleans OCR text, and incrementally builds a structured JSON output for each folder of documents.

## Workflow
1. **Configuration & Environment**
   - Loads environment variables from a `.env` file for Azure endpoints, API keys, and model/version info.

2. **Client Initialization**
   - Sets up Azure Document Intelligence and Azure OpenAI clients using credentials from the environment.

3. **Folder Iteration**
   - Iterates through folders (e.g., `LIVEDEMO1`, `LIVEDEMO2`, etc.), each representing a submission.

4. **OCR Processing**
   - For each image or PDF in the folder:
     - Runs OCR using Azure Document Intelligence.
     - Cleans and filters the OCR text.
     - Classifies the page type (e.g., NRIC, log card, sales agreement, application form).

5. **Page Classification & Filtering**
   - Skips irrelevant pages based on keywords.
   - Flags each page for its type (IC, log card, sales agreement, etc.).

6. **Prompt Construction & GPT Call**
   - For each page, constructs a prompt with the current JSON state and OCR text.
   - Calls Azure OpenAI GPT to update the JSON state according to strict schema and rules.
   - Merges new data into the running state, preserving existing valid values.

7. **Output**
   - After all pages are processed, saves the final structured JSON to `final_output.json` in the folder.
   - Logs all steps and intermediate results to `log.txt`.

## Required Python Packages
Install all dependencies with:

```
pip install azure-ai-documentintelligence azure-core openai python-dotenv
```

- `azure-ai-documentintelligence` – Azure Document Intelligence OCR client
- `azure-core` – Azure SDK core utilities
- `openai` – Azure OpenAI GPT client
- `python-dotenv` – Loads environment variables from `.env`



## Usage
1. Place your document folders (e.g., `LIVEDEMO1`, `LIVEDEMO2`, etc.) in the project directory.
2. Run the script:
   ```
   python imgocr_memory.py
   ```
3. Check each folder for `final_output.json` and review `log.txt` for processing details.

## Notes
- Only images (`.png`, `.jpg`, `.jpeg`) and PDFs are processed.

