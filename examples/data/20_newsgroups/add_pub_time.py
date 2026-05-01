#!/usr/bin/env python3
"""
Add pub_time field to 20 newsgroups dataset with random timestamps between 1/1/2025 and 1/31/2025.
"""

import json
import random
from datetime import datetime, timezone
from pathlib import Path

def generate_random_timestamp():
    """Generate a random timestamp between 1/1/2025 and 1/31/2025."""
    start_date = datetime(2025, 1, 1, tzinfo=timezone.utc)
    end_date = datetime(2025, 1, 31, tzinfo=timezone.utc)
    
    # Generate random timestamp between start and end dates
    random_seconds = random.randint(0, int((end_date - start_date).total_seconds()))
    random_timestamp = start_date.timestamp() + random_seconds
    
    return datetime.fromtimestamp(random_timestamp, tz=timezone.utc).isoformat()

def add_pub_time_to_dataset(input_file, output_file):
    """Add pub_time field to each document in the dataset."""
    print(f"Processing {input_file}...")
    
    with open(input_file, 'r', encoding='utf-8') as infile, \
         open(output_file, 'w', encoding='utf-8') as outfile:
        
        line_count = 0
        for line in infile:
            if line.strip():  # Skip empty lines
                try:
                    doc = json.loads(line.strip())
                    
                    # Add pub_time field with random timestamp
                    doc['pub_time'] = generate_random_timestamp()
                    
                    # Write the updated document
                    outfile.write(json.dumps(doc) + '\n')
                    line_count += 1
                    
                    if line_count % 1000 == 0:
                        print(f"Processed {line_count} documents...")
                        
                except json.JSONDecodeError as e:
                    print(f"Error parsing line {line_count + 1}: {e}")
                    continue
    
    print(f"✅ Successfully processed {line_count} documents")
    print(f"✅ Output saved to {output_file}")

if __name__ == "__main__":
    # Set up file paths
    data_dir = Path(__file__).parent
    input_file = data_dir / "20_newsgroups_15000.jsonl"
    output_file = data_dir / "20_newsgroups_15000_pub_time.jsonl"
    
    # Check if input file exists
    if not input_file.exists():
        print(f"❌ Input file not found: {input_file}")
        exit(1)
    
    # Add pub_time field to the dataset
    add_pub_time_to_dataset(input_file, output_file)
    
    print(f"\n🎉 Dataset with pub_time field created successfully!")
    print(f"📁 Input:  {input_file}")
    print(f"📁 Output: {output_file}")



