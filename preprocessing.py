import json
import uuid
import os
import re
from tqdm import tqdm
from collections import defaultdict

# ============================================
# CONFIGURATION
# ============================================
CONFIG = {
    "max_chunk_size": 1000,  # tokens (roughly 750 words)
    "chunk_overlap": 200,    # tokens overlap between chunks
    "min_text_length": 50,   # minimum characters for valid doc
    "sample_temporal_relations": 0.1,  # Keep only 10% of temporal data
    "sample_legislation_changes": 0.2,  # Keep only 20% of changes data
}

# Define base directory for data files
BASE_DATA_DIR = "/Users/apple/Downloads/DATASCRAPING"
OUTPUT_FILE = "final_processed_data.json"

# Explicit paths to JSON files or folders
DATA_PATHS = {
    "citizens_advice_dir": f"{BASE_DATA_DIR}/CitizensAdviceData",
    "uk_primary_legislation": f"{BASE_DATA_DIR}/FINALDATA/UK_PL_with_XML_text.json",
    "uk_secondary_legislation": f"{BASE_DATA_DIR}/FINALDATA/UK_SL_with_XML_text.json",
    "gdpr_articles": f"{BASE_DATA_DIR}/FINALDATA/gdpr_articles.json",
    "temporal_relationships": f"{BASE_DATA_DIR}/FINALDATA/temporal_relationships.json",
    "legislation_changes": f"{BASE_DATA_DIR}/FINALDATA/legislation_changes_1700_2025_complete.json"
}

# ============================================
# TEXT CHUNKING (CRITICAL FOR LONG DOCUMENTS)
# ============================================
def chunk_text_by_sentences(text, max_tokens=1000, overlap=200):
    """
    Chunks text by sentences while respecting token limits.
    Preserves legal structure (sections, subsections).
    """
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks = []
    current_chunk = []
    current_length = 0
    
    for sentence in sentences:
        sentence_tokens = len(sentence) // 4
        
        if current_length + sentence_tokens > max_tokens and current_chunk:
            chunks.append(" ".join(current_chunk))
            overlap_sentences = []
            overlap_length = 0
            for s in reversed(current_chunk):
                s_tokens = len(s) // 4
                if overlap_length + s_tokens < overlap:
                    overlap_sentences.insert(0, s)
                    overlap_length += s_tokens
                else:
                    break
            current_chunk = overlap_sentences
            current_length = overlap_length
        
        current_chunk.append(sentence)
        current_length += sentence_tokens
    
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    
    return chunks

# ============================================
# DEDUPLICATION
# ============================================
def deduplicate_by_text_hash(docs):
    """Remove exact duplicate text content."""
    seen = set()
    unique_docs = []
    
    for doc in docs:
        text_hash = hash(doc["text"])
        if text_hash not in seen:
            seen.add(text_hash)
            unique_docs.append(doc)
    
    return unique_docs

# ============================================
# SAMPLING FOR LARGE DATASETS
# ============================================
def sample_documents(docs, sample_rate):
    """Randomly sample documents to reduce volume."""
    import random
    sample_size = int(len(docs) * sample_rate)
    return random.sample(docs, sample_size)

# ============================================
# IMPROVED PREPROCESSING FUNCTIONS
# ============================================
def preprocess_with_chunking(docs, source_name, chunk_long_docs=True):
    """
    Generic preprocessing with chunking support.
    """
    processed = []
    stats = {"total": 0, "too_short": 0, "chunks_created": 0}
    
    for doc in tqdm(docs, desc=f"Processing {source_name}"):
        stats["total"] += 1
        text = doc.get("text", "").strip()
        if len(text) < CONFIG["min_text_length"]:
            stats["too_short"] += 1
            continue
        
        if chunk_long_docs and len(text) > CONFIG["max_chunk_size"] * 4:
            chunks = chunk_text_by_sentences(
                text, 
                max_tokens=CONFIG["max_chunk_size"],
                overlap=CONFIG["chunk_overlap"]
            )
            for i, chunk_text in enumerate(chunks):
                chunk_doc = doc.copy()
                chunk_doc["id"] = f"{doc['id']}_chunk_{i}"
                chunk_doc["text"] = chunk_text
                chunk_doc["chunk_index"] = i
                chunk_doc["total_chunks"] = len(chunks)
                processed.append(chunk_doc)
                stats["chunks_created"] += 1
        else:
            processed.append(doc)
    
    print(f"\n{source_name} Stats:")
    print(f"  Total processed: {len(processed)}")
    print(f"  Skipped (too short): {stats['too_short']}")
    print(f"  Chunks created: {stats['chunks_created']}")
    
    return processed

# ============================================
# HELPER FUNCTIONS
# ============================================
def process_citizens_advice(base_dir):
    """Process Citizens Advice JSON files in the specified directory and its subfolders."""
    docs = []
    if not os.path.exists(base_dir):
        print(f"Directory not found: {base_dir}")
        return docs
    
    for root, _, files in os.walk(base_dir):
        for file in files:
            if file.endswith(".json"):
                path = os.path.join(root, file)
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    meta = data.get("metadata", {})
                    content = data.get("content", {})
                    
                    text_parts = []
                    for section, section_data in content.items():
                        if isinstance(section_data, dict) and "paragraphs" in section_data:
                            text_parts.extend(section_data["paragraphs"])
                    text = "\n".join(text_parts).strip()
                    
                    if len(text) >= CONFIG["min_text_length"]:
                        docs.append({
                            "id": str(uuid.uuid4()),
                            "source": meta.get("source", "Citizens Advice UK"),
                            "url": meta.get("url"),
                            "title": meta.get("title", "Untitled"),
                            "category": meta.get("category", "N/A"),
                            "jurisdiction": meta.get("jurisdiction", {}).get("primary", "N/A"),
                            "text": text,
                            "last_updated": meta.get("last_updated"),
                            "scrape_date": meta.get("scrape_date"),
                        })
                except Exception as e:
                    print(f"Error reading {path}: {e}")
    return docs

def preprocess_gdpr_articles(file_path):
    """Process GDPR articles from a JSON file, extracting full text and metadata."""
    docs = []
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        if not isinstance(data, dict):
            print(f"Error: Expected a dictionary in {file_path}, got {type(data)}")
            return []
        
        for article_key, content in data.items():
            doc = {
                "id": str(uuid.uuid4()),
                "source": "GDPR Articles",
                "title": content.get("title", article_key),
                "article_id": article_key.replace("Article ", "") if article_key.startswith("Article ") else article_key,
                "url": content.get("url", "N/A"),
                "text": "",
            }
            
            raw_text = content.get("text", "").strip()
            if not raw_text:
                print(f"Warning: No text found for {article_key}")
                continue
            
            lines = raw_text.split("\n")
            cleaned_lines = []
            for line in lines:
                line = line.strip()
                if line and not any(
                    phrase in line for phrase in [
                        "Table of contents",
                        "Report error",
                        "→",
                        "←",
                        "GDPR",
                        f"Art. {doc['article_id']} GDPR"
                    ]
                ):
                    cleaned_lines.append(line)
            
            doc["text"] = "\n".join(cleaned_lines).strip()
            
            if len(doc["text"]) >= CONFIG["min_text_length"]:
                docs.append(doc)
            else:
                print(f"Skipping {article_key} (text too short: {len(doc['text'])} chars)")
        
        print(f"Processed {len(docs)} GDPR articles")
        return docs
    
    except Exception as e:
        print(f"Error reading GDPR articles from {file_path}: {e}")
        return []

def preprocess_uk_primary_legislation_raw(data):
    """Process UK Primary Legislation data from JSON, extracting full_text and metadata."""
    docs = []
    try:
        if not isinstance(data, list):
            print(f"Error: Expected a list in UK Primary Legislation data, got {type(data)}")
            return []
        
        for item in data:
            doc = {
                "id": str(uuid.uuid4()),
                "source": "UK Primary Legislation",
                "title": item.get("title", "Untitled"),
                "legislation_id": item.get("uri", "N/A").split("/")[-1],
                "uri": item.get("uri", "N/A"),
                "year": item.get("year", "N/A"),
                "enactment_date": item.get("enactment_date", "N/A"),
                "type": item.get("type", "N/A"),
                "long_title": item.get("long_title", ""),
                "text": "",
            }
            raw_text = item.get("full_text", "").strip()
            if not raw_text:
                print(f"Warning: No full_text found for legislation: {doc['title']}")
                continue
            
            clean_text = re.sub(r'<[^>]+>', '', raw_text)
            clean_text = re.sub(r'\n\s*\n+', '\n', clean_text)
            clean_text = re.sub(r'(Table of contents|Report error|→|←)', '', clean_text, flags=re.IGNORECASE)
            doc["text"] = clean_text.strip()
            
            if len(doc["text"]) >= CONFIG["min_text_length"]:
                docs.append(doc)
            else:
                print(f"Skipping legislation {doc['title']} (text too short: {len(doc['text'])} chars)")
        
        print(f"Processed {len(docs)} UK Primary Legislation documents")
        return docs
    
    except Exception as e:
        print(f"Error processing UK Primary Legislation data: {e}")
        return []

def preprocess_uk_secondary_legislation_raw(data):
    """Process UK Secondary Legislation data from JSON, extracting full_text and metadata."""
    docs = []
    try:
        if not isinstance(data, list):
            print(f"Error: Expected a list in UK Secondary Legislation data, got {type(data)}")
            return []
        
        for item in data:
            doc = {
                "id": str(uuid.uuid4()),
                "source": "UK Secondary Legislation",
                "title": item.get("title", "Untitled"),
                "legislation_id": item.get("uri", "N/A").split("/")[-1],
                "uri": item.get("uri", "N/A"),
                "year": item.get("year", "N/A"),
                "enactment_date": item.get("enactment_date", "N/A"),
                "type": item.get("type", "N/A"),
                "long_title": item.get("long_title", ""),
                "text": "",
            }
            raw_text = item.get("full_text", "").strip()
            if not raw_text:
                print(f"Warning: No full_text found for legislation: {doc['title']}")
                continue
            
            clean_text = re.sub(r'<[^>]+>', '', raw_text)
            clean_text = re.sub(r'\n\s*\n+', '\n', clean_text)
            clean_text = re.sub(r'(Table of contents|Report error|→|←)', '', clean_text, flags=re.IGNORECASE)
            doc["text"] = clean_text.strip()
            
            if len(doc["text"]) >= CONFIG["min_text_length"]:
                docs.append(doc)
            else:
                print(f"Skipping legislation {doc['title']} (text too short: {len(doc['text'])} chars)")
        
        print(f"Processed {len(docs)} UK Secondary Legislation documents")
        return docs
    
    except Exception as e:
        print(f"Error processing UK Secondary Legislation data: {e}")
        return []

def preprocess_temporal_relationships(file_path):
    """Placeholder: Load and process temporal relationships."""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return [{"id": str(uuid.uuid4()), "text": str(item), "source": "Temporal Relationships"} for item in data]
    except Exception as e:
        print(f"Error reading temporal relationships from {file_path}: {e}")
        return []

def preprocess_legislation_changes(file_path):
    """Placeholder: Load and process legislation changes."""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return [{"id": str(uuid.uuid4()), "text": str(item), "source": "Legislation Changes"} for item in data]
    except Exception as e:
        print(f"Error reading legislation changes from {file_path}: {e}")
        return []

# ============================================
# MAIN PREPROCESSING PIPELINE
# ============================================
def main_preprocessing_pipeline():
    """
    Complete preprocessing pipeline with explicit file paths.
    """
    all_processed = []
    
    # 1. Citizens Advice
    print("\n" + "="*50)
    print("PROCESSING CITIZENS ADVICE DATA")
    print("="*50)
    citizens_docs = process_citizens_advice(DATA_PATHS["citizens_advice_dir"])
    citizens_processed = preprocess_with_chunking(citizens_docs, "Citizens Advice", chunk_long_docs=True)
    all_processed.extend(citizens_processed)
    
    # 2. UK Primary Legislation
    print("\n" + "="*50)
    print("PROCESSING UK PRIMARY LEGISLATION")
    print("="*50)
    try:
        with open(DATA_PATHS["uk_primary_legislation"], 'r', encoding='utf-8') as f:
            uk_pl_data = json.load(f)
        uk_pl_processed = preprocess_with_chunking(
            preprocess_uk_primary_legislation_raw(uk_pl_data), 
            "UK Primary Legislation",
            chunk_long_docs=True
        )
        all_processed.extend(uk_pl_processed)
    except FileNotFoundError:
        print(f"File not found: {DATA_PATHS['uk_primary_legislation']}")
    
    # 3. UK Secondary Legislation
    print("\n" + "="*50)
    print("PROCESSING UK SECONDARY LEGISLATION")
    print("="*50)
    try:
        with open(DATA_PATHS["uk_secondary_legislation"], 'r', encoding='utf-8') as f:
            uk_sl_data = json.load(f)
        uk_sl_processed = preprocess_with_chunking(
            preprocess_uk_secondary_legislation_raw(uk_sl_data),
            "UK Secondary Legislation",
            chunk_long_docs=True
        )
        all_processed.extend(uk_sl_processed)
    except FileNotFoundError:
        print(f"File not found: {DATA_PATHS['uk_secondary_legislation']}")
    
    # 4. GDPR Articles
    print("\n" + "="*50)
    print("PROCESSING GDPR ARTICLES")
    print("="*50)
    gdpr_docs = preprocess_gdpr_articles(DATA_PATHS["gdpr_articles"])
    gdpr_processed = preprocess_with_chunking(gdpr_docs, "GDPR Articles", chunk_long_docs=True)
    all_processed.extend(gdpr_processed)
    
    # 5. Temporal Relationships (Sampled)
    print("\n" + "="*50)
    print("PROCESSING TEMPORAL RELATIONSHIPS (SAMPLING)")
    print("="*50)
    temporal_docs = preprocess_temporal_relationships(DATA_PATHS["temporal_relationships"])
    temporal_sampled = sample_documents(temporal_docs, CONFIG["sample_temporal_relations"])
    print(f"  Sampled {len(temporal_sampled)} from {len(temporal_docs)} temporal docs")
    all_processed.extend(temporal_sampled)
    
    # 6. Legislation Changes (Sampled)
    print("\n" + "="*50)
    print("PROCESSING LEGISLATION CHANGES (SAMPLING)")
    print("="*50)
    changes_docs = preprocess_legislation_changes(DATA_PATHS["legislation_changes"])
    changes_sampled = sample_documents(changes_docs, CONFIG["sample_legislation_changes"])
    print(f"  Sampled {len(changes_sampled)} from {len(changes_docs)} change docs")
    all_processed.extend(changes_sampled)
    
    # 7. Deduplication
    print("\n" + "="*50)
    print("DEDUPLICATING")
    print("="*50)
    before_dedup = len(all_processed)
    all_processed = deduplicate_by_text_hash(all_processed)
    print(f"  Removed {before_dedup - len(all_processed)} duplicates")
    
    # 8. Save Final Processed Data
    print("\n" + "="*50)
    print("SAVING PROCESSED DATA")
    print("="*50)
    output_path = os.path.join(BASE_DATA_DIR, OUTPUT_FILE)
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(all_processed, f, indent=2)
        print(f"\n✅ FINAL DATASET: {len(all_processed)} documents")
        print(f"   Saved to: {output_path}")
    except Exception as e:
        print(f"Error saving to {output_path}: {e}")
    
    # Print distribution
    print("\n📊 DATA DISTRIBUTION:")
    source_counts = defaultdict(int)
    for doc in all_processed:
        source_counts[doc.get("source", "Unknown")] += 1
    
    for source, count in sorted(source_counts.items(), key=lambda x: -x[1]):
        percentage = (count / len(all_processed)) * 100
        print(f"   {source}: {count:,} ({percentage:.1f}%)")
    
    return all_processed

# ============================================
# RUN PIPELINE
# ============================================
if __name__ == "__main__":
    # Verify base directory exists
    if not os.path.exists(BASE_DATA_DIR):
        print(f"Base data directory not found: {BASE_DATA_DIR}")
        print("Please ensure the directory and all data files/folders exist.")
    else:
        final_data = main_preprocessing_pipeline()