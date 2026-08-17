"""
ocr_pdfs.py — Telugu PDF OCR Pipeline

Extracts Telugu (and English) text from PDF files using EasyOCR with 2x resolution
rendering via PyMuPDF. Appends extracted text to a specified output file.

Dependencies:
    pip install pymupdf easyocr numpy

Usage:
    python3 ocr_pdfs.py --input_folder /path/to/pdfs --output /path/to/output.txt
"""

import os
import argparse
import numpy as np
import pymupdf
import easyocr


def process_pdfs_in_folder(folder_path: str, output_path: str) -> None:
    """
    Scans a folder for PDF files, performs OCR on each page using EasyOCR,
    and appends the extracted text to the output file.

    Args:
        folder_path: Path to the directory containing PDF files.
        output_path: Path to the output text file (appended to, not overwritten).
    """
    print(f"Scanning folder: {folder_path}")

    pdf_files = [
        f for f in os.listdir(folder_path)
        if f.lower().endswith('.pdf')
    ]

    if not pdf_files:
        print("No PDF files found in the specified folder.")
        return

    print(f"Found {len(pdf_files)} PDF(s). Starting batch extraction...\n")

    # Initialize EasyOCR for Telugu + English
    reader = easyocr.Reader(['te', 'en'], gpu=False)

    total_words_all_docs = 0

    with open(output_path, 'a', encoding='utf-8') as out_file:

        for pdf_file in pdf_files:

            file_path = os.path.join(folder_path, pdf_file)
            print(f"--- Processing: {pdf_file} ---")

            doc = pymupdf.open(file_path)
            total_pages = len(doc)
            doc_words = 0

            for page_num in range(total_pages):

                page = doc[page_num]

                # Render at 2x resolution for better OCR accuracy
                matrix = pymupdf.Matrix(2.0, 2.0)
                pix = page.get_pixmap(matrix=matrix, alpha=False)

                # Convert PDF page → NumPy image array
                img_array = np.frombuffer(
                    pix.samples,
                    dtype=np.uint8
                ).reshape(pix.h, pix.w, pix.n)

                # Run OCR (Telugu + English)
                result = reader.readtext(img_array, detail=0)

                extracted_text = " ".join(result)
                out_file.write(extracted_text + "\n")

                doc_words += len(extracted_text.split())

                if (page_num + 1) % 10 == 0 or (page_num + 1) == total_pages:
                    print(f"  Page {page_num + 1}/{total_pages} processed.")

            doc.close()
            total_words_all_docs += doc_words
            print(f"Finished {pdf_file}. Words extracted: {doc_words:,}\n")

    print("=== Batch OCR Complete ===")
    print(f"Total words extracted across all documents: {total_words_all_docs:,}")
    print(f"Estimated tokens: ~{int(total_words_all_docs * 1.3):,}")
    print(f"All text appended to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Batch OCR pipeline for Telugu PDF documents using EasyOCR."
    )
    parser.add_argument(
        "--input_folder",
        required=True,
        help="Path to the folder containing PDF files."
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path to the output text file (text is appended)."
    )
    args = parser.parse_args()

    process_pdfs_in_folder(args.input_folder, args.output)


if __name__ == "__main__":
    main()
