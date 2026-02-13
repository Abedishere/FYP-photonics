#!/usr/bin/env python3
"""
Automated MZI Image Downloader
===============================
Downloads MZI microscope images from open-access papers using direct image URLs.
This script bypasses paywalls by accessing the actual image hosting URLs.
"""

import requests
import os
from pathlib import Path
import time

# Setup paths
DATASET_ROOT = Path(__file__).parent
IMAGES_DIR = DATASET_ROOT / "images" / "raw_downloaded"
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
    'Accept': 'image/webp,image/apng,image/*,*/*;q=0.8',
    'Referer': 'https://www.nature.com/',
}

# Direct image URLs extracted from papers (HIGH QUALITY!)
# These are the actual hosting URLs for figures, not the paper pages
IMAGE_DOWNLOADS = [
    {
        "url": "https://media.springernature.com/lw685/springer-static/image/art%3A10.1038%2Fsrep39058/MediaObjects/41598_2016_Article_BFsrep39058_Fig1_HTML.jpg",
        "filename": "nature_srep39058_fig1_topology.jpg",
        "paper": "Nature Scientific Reports srep39058",
        "description": "Topology of silicon PIC for MCF switching - shows complete MZI structure"
    },
    {
        "url": "https://media.springernature.com/lw685/springer-static/image/art%3A10.1038%2Fsrep39058/MediaObjects/41598_2016_Article_BFsrep39058_Fig2_HTML.jpg",
        "filename": "nature_srep39058_fig2_fabricated.jpg",
        "paper": "Nature Scientific Reports srep39058",
        "description": "Fabricated silicon PIC - microscope image showing grating couplers and heaters"
    },
    {
        "url": "https://media.springernature.com/lw685/springer-static/image/art%3A10.1038%2Fsrep39058/MediaObjects/41598_2016_Article_BFsrep39058_Fig3_HTML.jpg",
        "filename": "nature_srep39058_fig3_performance.jpg",
        "paper": "Nature Scientific Reports srep39058",
        "description": "MZI performance characterization"
    },
    {
        "url": "https://media.springernature.com/lw685/springer-static/image/art%3A10.1038%2Fsrep39058/MediaObjects/41598_2016_Article_BFsrep39058_Fig4_HTML.jpg",
        "filename": "nature_srep39058_fig4_transmission.jpg",
        "paper": "Nature Scientific Reports srep39058",
        "description": "Transmission measurements for bar/cross configurations"
    },
    # Try full resolution versions
    {
        "url": "https://media.springernature.com/full/springer-static/image/art%3A10.1038%2Fsrep39058/MediaObjects/41598_2016_Article_BFsrep39058_Fig2_HTML.jpg",
        "filename": "nature_srep39058_fig2_full_res.jpg",
        "paper": "Nature Scientific Reports srep39058",
        "description": "Full resolution Fig 2"
    },
]

# Additional papers with known image patterns
ARXIV_PAPERS = [
    {
        "paper_id": "1607.07571",
        "base_url": "https://arxiv.org/pdf/1607.07571.pdf",
        "description": "Graphene heater MZI (FREE PDF)"
    }
]


def download_image(url, filename, description):
    """Download a single image with error handling."""
    filepath = IMAGES_DIR / filename
    
    # Skip if already downloaded
    if filepath.exists() and filepath.stat().st_size > 5000:
        print(f"  ✓ Already exists: {filename}")
        return True
    
    print(f"\n  Downloading: {description}")
    print(f"  URL: {url[:60]}...")
    
    try:
        response = requests.get(url, headers=HEADERS, timeout=30, stream=True)
        response.raise_for_status()
        
        # Check if it's actually an image
        content_type = response.headers.get('content-type', '')
        if 'image' not in content_type.lower():
            print(f"  ✗ Not an image: {content_type}")
            return False
        
        # Download
        with open(filepath, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        
        size_kb = filepath.stat().st_size // 1024
        if size_kb < 5:
            filepath.unlink()
            print(f"  ✗ Too small: {size_kb} KB")
            return False
        
        print(f"  ✓ Downloaded: {filename} ({size_kb} KB)")
        return True
        
    except requests.exceptions.RequestException as e:
        print(f"  ✗ Failed: {e}")
        return False
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False


def main():
    """Main download function."""
    print("="*70)
    print("MZI Image Downloader - Direct URLs")
    print("="*70)
    print(f"Download directory: {IMAGES_DIR}")
    print(f"Total images to download: {len(IMAGE_DOWNLOADS)}")
    print("="*70)
    
    downloaded = 0
    failed = 0
    
    for idx, img_info in enumerate(IMAGE_DOWNLOADS, 1):
        print(f"\n[{idx}/{len(IMAGE_DOWNLOADS)}] {img_info['paper']}")
        
        success = download_image(
            img_info['url'],
            img_info['filename'],
            img_info['description']
        )
        
        if success:
            downloaded += 1
        else:
            failed += 1
        
        time.sleep(1)  # Be polite to servers
    
    print("\n" + "="*70)
    print("DOWNLOAD COMPLETE")
    print("="*70)
    print(f"✓ Successfully downloaded: {downloaded} images")
    print(f"✗ Failed: {failed} images")
    print(f"📁 Location: {IMAGES_DIR}")
    print("="*70)
    
    if downloaded > 0:
        print("\n✓ SUCCESS! You now have MZI images ready for annotation!")
        print("\nNext steps:")
        print("1. Review images in:", IMAGES_DIR)
        print("2. Move good images to: images/train/")
        print("3. Install LabelImg: pip install labelImg")
        print("4. Start annotating: labelImg")
    else:
        print("\n⚠️ No images downloaded.")
        print("\nAlternative: Use manual screenshot method:")
        print("1. Open browser")
        print("2. Go to: https://www.nature.com/articles/srep39058")
        print("3. Right-click figures → Save Image As...")
        print("4. Save to:", IMAGES_DIR)


if __name__ == "__main__":
    main()
