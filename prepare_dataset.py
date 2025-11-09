"""
Dataset Preparation Helper
Fixes missing validation split and verifies dataset structure
"""

import shutil
from pathlib import Path
import random
import yaml


def create_validation_split(data_dir: str, split_ratio: float = 0.8, seed: int = 42):
    """
    Create validation split from training data
    
    Args:
        data_dir: Root data directory
        split_ratio: Ratio of training data (0.8 = 80% train, 20% val)
        seed: Random seed for reproducibility
    """
    random.seed(seed)
    
    data_path = Path(data_dir)
    train_img_dir = data_path / 'train' / 'images'
    train_label_dir = data_path / 'train' / 'labels'
    
    # Get all training images
    train_imgs = list(train_img_dir.glob('*.jpg')) + \
                 list(train_img_dir.glob('*.png')) + \
                 list(train_img_dir.glob('*.jpeg'))
    
    if len(train_imgs) == 0:
        print("❌ No training images found!")
        return False
    
    print(f"📊 Found {len(train_imgs)} training images")
    
    # Shuffle
    random.shuffle(train_imgs)
    
    # Calculate split
    split_idx = int(len(train_imgs) * split_ratio)
    val_imgs = train_imgs[split_idx:]
    
    print(f"✂️  Splitting: {split_idx} train, {len(val_imgs)} validation")
    
    # Create validation directories
    val_img_dir = data_path / 'valid' / 'images'
    val_label_dir = data_path / 'valid' / 'labels'
    
    val_img_dir.mkdir(parents=True, exist_ok=True)
    val_label_dir.mkdir(parents=True, exist_ok=True)
    
    # Move files to validation
    moved_count = 0
    for img_path in val_imgs:
        label_path = train_label_dir / (img_path.stem + '.txt')
        
        try:
            # Move image
            shutil.move(str(img_path), str(val_img_dir / img_path.name))
            
            # Move label if exists
            if label_path.exists():
                shutil.move(str(label_path), str(val_label_dir / label_path.name))
            
            moved_count += 1
        except Exception as e:
            print(f"⚠️  Error moving {img_path.name}: {e}")
    
    print(f"✅ Successfully created validation split!")
    print(f"   Moved {moved_count} images to validation")
    
    return True


def verify_dataset_structure(data_dir: str):
    """
    Verify dataset structure is correct
    """
    data_path = Path(data_dir)
    
    print("\n🔍 Verifying dataset structure...")
    
    required_paths = [
        data_path / 'data.yaml',
        data_path / 'train' / 'images',
        data_path / 'train' / 'labels',
        data_path / 'valid' / 'images',
        data_path / 'valid' / 'labels'
    ]
    
    all_exist = True
    for path in required_paths:
        exists = path.exists()
        status = "✅" if exists else "❌"
        print(f"   {status} {path.relative_to(data_path.parent)}")
        all_exist = all_exist and exists
    
    if not all_exist:
        print("\n❌ Dataset structure is incomplete!")
        return False
    
    # Count files
    train_imgs = len(list((data_path / 'train' / 'images').glob('*')))
    train_labels = len(list((data_path / 'train' / 'labels').glob('*.txt')))
    val_imgs = len(list((data_path / 'valid' / 'images').glob('*')))
    val_labels = len(list((data_path / 'valid' / 'labels').glob('*.txt')))
    
    print(f"\n📊 Dataset Statistics:")
    print(f"   Training:   {train_imgs} images, {train_labels} labels")
    print(f"   Validation: {val_imgs} images, {val_labels} labels")
    
    # Check data.yaml
    try:
        with open(data_path / 'data.yaml', 'r') as f:
            config = yaml.safe_load(f)
        print(f"\n📋 Dataset Config:")
        print(f"   Classes: {config.get('names', 'Unknown')}")
        print(f"   Num Classes: {config.get('nc', 'Unknown')}")
    except Exception as e:
        print(f"⚠️  Could not read data.yaml: {e}")
    
    if train_imgs == 0:
        print("\n❌ No training images found!")
        return False
    
    if val_imgs == 0:
        print("\n⚠️  Warning: No validation images!")
        return False
    
    print("\n✅ Dataset structure is valid!")
    return True


def update_data_yaml(data_dir: str):
    """
    Update data.yaml with correct paths
    """
    data_path = Path(data_dir)
    yaml_path = data_path / 'data.yaml'
    
    if not yaml_path.exists():
        print("❌ data.yaml not found!")
        return False
    
    # Read existing config
    with open(yaml_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Update paths (use relative paths from data.yaml location)
    config['train'] = str(data_path / 'train' / 'images')
    config['val'] = str(data_path / 'valid' / 'images')
    
    # Write back
    with open(yaml_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    print("✅ Updated data.yaml with correct paths")
    return True


if __name__ == "__main__":
    import sys
    
    # Get data directory from command line or use default
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data"
    
    print("=" * 60)
    print("🏀 SportVot Ball Detection - Dataset Preparation")
    print("=" * 60)
    
    # Check if validation split exists
    data_path = Path(data_dir)
    valid_exists = (data_path / 'valid' / 'images').exists()
    
    if not valid_exists:
        print("\n⚠️  Validation split not found!")
        print("Creating validation split from training data...\n")
        
        success = create_validation_split(data_dir, split_ratio=0.8)
        
        if not success:
            print("\n❌ Failed to create validation split!")
            print("Please check your dataset structure.")
            sys.exit(1)
    else:
        print("\n✅ Validation split already exists")
    
    # Update data.yaml
    update_data_yaml(data_dir)
    
    # Verify structure
    is_valid = verify_dataset_structure(data_dir)
    
    if is_valid:
        print("\n" + "=" * 60)
        print("✅ Dataset is ready for training!")
        print("=" * 60)
        print("\n📝 Next steps:")
        print("   1. Review config.yaml")
        print("   2. Run: python src/training/train.py")
        print("   3. Monitor training with TensorBoard")
    else:
        print("\n" + "=" * 60)
        print("❌ Dataset preparation failed!")
        print("=" * 60)
        print("\n💡 Troubleshooting:")
        print("   - Check if images exist in data/train/images/")
        print("   - Check if labels exist in data/train/labels/")
        print("   - Verify data.yaml is present")
        sys.exit(1)
