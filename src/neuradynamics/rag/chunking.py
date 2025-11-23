# neuradynamics/rag/chunking.py
import uuid
from PyPDF2 import PdfReader
from typing import List, Dict
import re

def extract_text_from_pdf(path: str) -> str:
    reader = PdfReader(path)
    pages = []
    for p in reader.pages:
        pages.append(p.extract_text() or "")
    return "\n".join(pages)

def recursive_text_splitter(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> List[str]:
    separators = ["\n\n", "\n", " ", ""]
    
    def _split_text_recursively(text: str, separators: List[str]) -> List[str]:
        """
        Splits text into units that are smaller than chunk_size using the given separators hierarchy.
        """
        final_units = []
        separator = separators[-1]
        new_separators = []
        
        # Find the best separator to use
        for i, sep in enumerate(separators):
            if sep == "":
                separator = ""
                break
            if sep in text:
                separator = sep
                new_separators = separators[i+1:]
                break
        
        # Split
        splits = text.split(separator) if separator else list(text)
        
        # Process splits
        for s in splits:
            if not s:
                continue
            # If the split is small enough or we ran out of separators, keep it
            if len(s) <= chunk_size or not new_separators:
                final_units.append(s)
            else:
                # Otherwise, recurse
                final_units.extend(_split_text_recursively(s, new_separators))
        return final_units

    # 1. Get atomic units
    units = _split_text_recursively(text, separators)
    
    # 2. Merge units into chunks with overlap
    chunks = []
    current_chunk = []
    current_len = 0
    
    # Helper to join chunk parts (naive join with space for simplicity, 
    # though ideally we'd track the original separator)
    def join_chunk(parts):
        return " ".join(parts)

    for unit in units:
        unit_len = len(unit)
        
        # If adding this unit exceeds chunk size
        if current_len + unit_len + 1 > chunk_size and current_chunk:
            # Emit current chunk
            chunks.append(join_chunk(current_chunk))
            
            # Backtrack for overlap
            # We want to keep the last N chars/units such that they sum up to chunk_overlap
            overlap_chunk = []
            overlap_len = 0
            for u in reversed(current_chunk):
                if overlap_len + len(u) + 1 <= chunk_overlap:
                    overlap_chunk.insert(0, u)
                    overlap_len += len(u) + 1
                else:
                    break
            
            current_chunk = overlap_chunk
            current_len = overlap_len
            
        current_chunk.append(unit)
        current_len += unit_len + 1
        
    if current_chunk:
        chunks.append(join_chunk(current_chunk))
        
    return chunks

def chunk_pdf_text(path: str, chunk_size: int = 1000, chunk_overlap: int = 200):
    text = extract_text_from_pdf(path)
    chunks = recursive_text_splitter(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    docs = []
    for i, c in enumerate(chunks):
        docs.append({
            "id": str(uuid.uuid4()),
            "text": c,
            "metadata": {"chunk_index": i}
        })
    return docs
