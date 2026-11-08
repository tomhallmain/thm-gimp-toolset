#!/usr/bin/env python3
"""
Pre-download AI models during installation.

This script downloads all required AI models to avoid runtime downloads.
Run this after installing dependencies to pre-download models.
"""

import os
import sys
from pathlib import Path

# Add src to path
script_dir = Path(__file__).parent
project_root = script_dir.parent
src_dir = project_root / "src"
sys.path.insert(0, str(src_dir))

# Set environment variable to indicate worker mode (prevents GIMP imports)
os.environ["GIMP_TOOLSET_WORKER_MODE"] = "1"

from thm_gimp_toolset.utils.translations import _  # noqa: E402

def download_models():
    """Download all AI models."""
    print(_("Downloading AI models..."))
    print("=" * 60)
    
    try:
        from thm_gimp_toolset.tools.model_manager import ModelManager
        
        # Initialize model manager
        models_dir = project_root / "models"
        manager = ModelManager(models_dir=str(models_dir))
        
        print(_("Models directory: {0}").format(models_dir))
        print()
        
        # Download CLIP-SAM model
        print(_("[1/4] Downloading CLIP-SAM model..."))
        try:
            model = manager.get_model("clip-sam")
            print(_("[OK] CLIP-SAM model loaded successfully"))
            
            # Trigger model loading to ensure all components are downloaded
            # This will download CLIP weights and MobileSAM checkpoint
            print("  " + _("Triggering model initialization to download components..."))
            try:
                from PIL import Image
                import numpy as np
                
                # Create a dummy image to trigger model loading
                dummy_image = Image.new('RGB', (100, 100), color='white')
                dummy_array = np.array(dummy_image)
                
                # This will trigger CLIP and SAM loading
                # We'll catch any errors but continue
                try:
                    result = model.segment(dummy_image, "test")
                    print("  " + _("[OK] Model components downloaded and verified"))
                except Exception as e:
                    # Model might not work with dummy image, but components should be downloaded
                    print("  " + _("[WARN] Model test failed (expected): {0}").format(e))
                    print("  " + _("[OK] Model components should be downloaded"))
            except Exception as e:
                print("  " + _("⚠ Could not verify model: {0}").format(e))
                print("  " + _("Model files may still be downloading..."))

            # Light HQ-SAM, a small alternative mask decoder; the larger
            # HQ-SAM models (1-2.5 GB) download when first chosen.
            try:
                model._load_sam("hq-sam-tiny")
                print("  " + _("[OK] HQ-SAM tiny"))
            except Exception as e:
                print("  " + _("[WARN] HQ-SAM tiny not downloaded (downloads on first use): {0}").format(e))
            
        except Exception as e:
            print(_("[ERROR] Failed to download CLIP-SAM model: {0}").format(e))
            print("  " + _("Models will be downloaded on first use instead."))
            return False

        # The two models super-resolution's "auto" choice uses.
        print(_("[2/4] Downloading Real-ESRGAN weights..."))
        try:
            from thm_gimp_toolset.tools import upscale_model

            for name in ("realesrgan-x2plus", "realesrgan-x4plus"):
                print("  " + _("[OK] {0}").format(upscale_model.weights_path(name)))
        except Exception as e:
            print(_("[ERROR] Failed to download Real-ESRGAN weights: {0}").format(e))
            print("  " + _("Models will be downloaded on first use instead."))
            return False

        # Background removal's "auto" model; creating the session downloads it.
        print(_("[3/4] Downloading background removal model..."))
        try:
            from thm_gimp_toolset.tools import rembg_model

            rembg_model.get_session(rembg_model.DEFAULT_MODEL)
            print("  " + _("[OK] {0}").format(rembg_model.DEFAULT_MODEL))
        except Exception as e:
            print(_("[ERROR] Failed to download background removal model: {0}").format(e))
            print("  " + _("Models will be downloaded on first use instead."))
            return False

        # Text-select's owlv2-boxes mode.
        print(_("[4/4] Downloading OWLv2 detector..."))
        try:
            from thm_gimp_toolset.tools.models.owlv2_detector import OWLv2Detector

            OWLv2Detector(models_dir).load()
            print("  " + _("[OK] OWLv2"))
        except Exception as e:
            print(_("[ERROR] Failed to download OWLv2: {0}").format(e))
            print("  " + _("Models will be downloaded on first use instead."))
            return False
        
        print()
        print("=" * 60)
        print(_("Model download complete!"))
        print()
        print(_("Models are stored in:"))
        print("  {0}".format(models_dir))
        return True
        
    except ImportError as e:
        print(_("[ERROR] Model dependencies not installed: {0}").format(e))
        print()
        print(_("Install model dependencies first:"))
        print("  pip install -e '.[models]'")
        return False
    except Exception as e:
        print(_("[ERROR] Error downloading models: {0}").format(e))
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = download_models()
    sys.exit(0 if success else 1)

