"""
GIMP API interaction utilities.

This module provides helper functions for common GIMP operations
like saving layers, creating selections, and loading images.
"""

import os
import array
from gi.repository import Gimp, GObject, Gio, GLib, Gegl

from ..utils.logging_setup import get_logger

logger = get_logger("plugin.gimp_bridge")


class GimpBridge:
    """Bridge class for GIMP API interactions."""

    @staticmethod
    def _get_pdb():
        """Get the GIMP PDB (Procedure Database) instance."""
        return Gimp.get_pdb()

    @staticmethod
    def save_drawable_only(image, drawable, file_path):
        """
        Export only ``drawable``'s pixels, at its own size, to a PNG.
        ``save_layer_to_file`` exports the whole visible image, since GIMP's
        export procedures take an image, not a layer. So this copies the
        layer into a temporary image, shown at full opacity, and exports that.

        Returns:
            True if successful, False otherwise
        """
        temp_image = Gimp.Image.new(drawable.get_width(), drawable.get_height(), image.get_base_type())
        try:
            layer = Gimp.Layer.new_from_drawable(drawable, temp_image)
            temp_image.insert_layer(layer, None, 0)
            layer.set_offsets(0, 0)
            layer.set_visible(True)
            layer.set_opacity(100.0)
            return GimpBridge.save_layer_to_file(temp_image, layer, file_path)
        except Exception as e:
            logger.error(f"Could not export the layer on its own: {e}", exc_info=True)
            return False
        finally:
            temp_image.delete()

    @staticmethod
    def drawable_offsets(drawable):
        """``(x, y)`` of ``drawable``'s top-left corner on the canvas."""
        result = tuple(drawable.get_offsets())
        # PyGObject may put the C function's boolean return value first.
        return (result[1], result[2]) if len(result) == 3 else (result[0], result[1])

    @staticmethod
    def save_layer_to_file(image, drawable, file_path):
        """
        Save a GIMP layer to a PNG file.
        
        Args:
            image: GIMP image object
            drawable: GIMP drawable object (layer)
            file_path: Path to save the file
        Returns:
            True if successful, False otherwise
        """
        try:
            logger.debug(f"Saving layer to file: {file_path}")
            
            # Method 1: Try the simplest approach first - export the drawable directly
            pdb = GimpBridge._get_pdb()
            export_proc = pdb.lookup_procedure("file-png-export")
            
            if not export_proc:
                logger.error("Procedure 'file-png-export' not found")
                return False
            
            # Create a simple export config
            export_config = export_proc.create_config()
            export_config.set_property("run-mode", Gimp.RunMode.NONINTERACTIVE)
            export_config.set_property("image", image)
            
            # Some versions of GIMP require drawable to be set
            try:
                export_config.set_property("drawable", drawable)
            except:
                pass  # Some versions don't have this property
            
            gio_file = Gio.File.new_for_path(file_path)
            export_config.set_property("file", gio_file)
            
            # Set PNG options
            try:
                export_config.set_property("compression", 0)  # No compression for speed
                export_config.set_property("interlaced", False)
                export_config.set_property("save-transparent", True)
            except Exception as e:
                logger.debug(f"Could not set some PNG properties: {e}")
            
            # Run export
            export_result = export_proc.run(export_config)
            
            success = False
            if export_result and export_result.length() > 0:
                status = export_result.index(0)
                if status == Gimp.PDBStatusType.SUCCESS and os.path.exists(file_path):
                    logger.info(f"Successfully saved layer to: {file_path}")
                    success = True
                else:
                    logger.error(f"Export failed with status: {status}")
                    success = False
            
            return success
            
        except Exception as e:
            logger.error(f"Error saving layer to file: {e}", exc_info=True)
            return False
    
    @staticmethod
    def _validate_saved_image(file_path):
        """
        Check that an exported image is not blank: zero-sized, fully
        transparent, or every pixel identical, which is what a failed export
        produces. A near-uniform image with a small subject is valid.

        Args:
            file_path: Path to the image file

        Returns:
            False if the image is blank; True otherwise, including when it
            can't be read (validation errors never block a run)
        """
        try:
            from PIL import Image
            import numpy as np

            with Image.open(file_path) as img:
                width, height = img.size
                if width == 0 or height == 0:
                    logger.warning(f"Image has zero dimensions: {width}x{height}")
                    return False
                pixels = np.array(img.convert("RGBA")).reshape(-1, 4)

            if not pixels[:, 3].any():
                logger.warning(f"Image appears to be blank (fully transparent): {file_path}")
                return False
            if (pixels == pixels[0]).all():
                logger.warning(f"Image appears to be blank (all pixels identical): {file_path}")
                return False

            logger.debug(f"Image validation passed: {width}x{height}")
            return True

        except ImportError:
            # PIL not available - skip validation
            logger.debug("PIL not available, skipping image validation")
            return True
        except Exception as e:
            logger.warning(f"Could not validate image (assuming valid): {e}")
            # If validation fails, assume it's valid (don't block on validation errors)
            return True

    @staticmethod
    def load_image_as_layer(image, file_path, layer_name=None, offsets=None):
        """
        Load an image file as a new layer.

        Args:
            image: GIMP image object
            file_path: Path to image file
            layer_name: Optional name for the new layer
            offsets: ``(x, y)`` canvas position for the layer (default: top-left)

        Returns:
            New layer object, or None if failed

        Raises:
            FileNotFoundError: If file doesn't exist
            RuntimeError: If loading fails
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Image file not found: {file_path}")

        if not image:
            raise ValueError("Invalid image object")

        try:
            logger.debug(f"Loading image as layer: {file_path}")
            
            # Always use the alternative method which properly adds the layer to the image
            layer = GimpBridge._load_image_as_layer_alternative(image, file_path, layer_name)
            if layer is not None and offsets:
                layer.set_offsets(*offsets)
            return layer

        except Exception as e:
            logger.error(f"Error loading image as layer: {e}", exc_info=True)
            return None

    @staticmethod
    def open_image_in_new_display(file_path):
        """
        Load an image file as a new GIMP image and show it in its own window.

        Returns:
            The new Gimp.Image

        Raises:
            FileNotFoundError: If the file doesn't exist
            RuntimeError: If GIMP can't load it
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Image file not found: {file_path}")

        load_proc = GimpBridge._get_file_load_procedure(file_path)
        if not load_proc:
            raise RuntimeError(f"Could not find file-load procedure for: {file_path}")

        config = load_proc.create_config()
        config.set_property("run-mode", Gimp.RunMode.NONINTERACTIVE)
        config.set_property("file", Gio.File.new_for_path(file_path))
        result = load_proc.run(config)
        if not result or result.length() < 2 or result.index(0) != Gimp.PDBStatusType.SUCCESS:
            raise RuntimeError(f"Failed to load image file: {file_path}")

        loaded_image = result.index(1)
        Gimp.Display.new(loaded_image)
        Gimp.displays_flush()
        return loaded_image

    @staticmethod
    def _load_image_as_layer_alternative(image, file_path, layer_name=None):
        """Alternative method to load image as layer."""
        try:
            pdb = GimpBridge._get_pdb()
            
            # Load as a new image first using file-type-specific procedure
            load_proc = GimpBridge._get_file_load_procedure(file_path)
            if not load_proc:
                raise RuntimeError(f"Could not find file-load procedure for: {file_path}")
            
            config = load_proc.create_config()
            config.set_property("run-mode", Gimp.RunMode.NONINTERACTIVE)
            gio_file = Gio.File.new_for_path(file_path)
            config.set_property("file", gio_file)
            
            result = load_proc.run(config)
            if not result or result.length() == 0:
                raise RuntimeError("Failed to load image file")
            
            # In GIMP 3.0, file-load procedures return (status, image)
            status = result.index(0)
            if status != Gimp.PDBStatusType.SUCCESS:
                raise RuntimeError(f"Failed to load image file: status={status}")
            
            # Get the image from the second index
            if result.length() < 2:
                raise RuntimeError("Load result missing image")
            loaded_image = result.index(1)
            if not loaded_image:
                raise RuntimeError("No image returned from load")
            
            # Get the first layer from the loaded image
            # Use get_layers() for GIMP 3.0
            layers_result = loaded_image.get_layers()
            if isinstance(layers_result, tuple) and len(layers_result) > 0:
                layers = layers_result[0] if len(layers_result[0]) > 0 else []
            else:
                layers = layers_result if isinstance(layers_result, list) else []
            
            if not layers or len(layers) == 0:
                loaded_image.delete()
                raise RuntimeError("Loaded image has no layers")
            
            source_layer = layers[0]
            
            # Create a new layer in the target image
            width = source_layer.get_width()
            height = source_layer.get_height()
            
            # Determine layer type
            try:
                has_alpha = source_layer.has_alpha()
                # Try to determine if it's RGB or grayscale
                base_type = image.get_base_type()
                if base_type == Gimp.ImageBaseType.RGB:
                    layer_type = Gimp.ImageType.RGBA_IMAGE if has_alpha else Gimp.ImageType.RGB_IMAGE
                elif base_type == Gimp.ImageBaseType.GRAY:
                    layer_type = Gimp.ImageType.GRAYA_IMAGE if has_alpha else Gimp.ImageType.GRAY_IMAGE
                else:
                    layer_type = Gimp.ImageType.RGBA_IMAGE  # Default
            except:
                layer_type = Gimp.ImageType.RGBA_IMAGE
            
            new_layer = Gimp.Layer.new(
                image,
                layer_name or source_layer.get_name() or "Loaded Layer",
                width,
                height,
                layer_type,
                100.0,
                Gimp.LayerMode.NORMAL
            )
            image.insert_layer(new_layer, None, 0)
            
            # FIXED: Copy pixel data using correct Gegl.Buffer.copy() signature
            try:
                # Get the source buffer and destination buffer
                src_buffer = source_layer.get_buffer()
                dest_buffer = new_layer.get_buffer()
                
                # Create rectangles for source and destination
                src_rect = Gegl.Rectangle.new(0, 0, width, height)
                dst_rect = Gegl.Rectangle.new(0, 0, width, height)
                
                # Use the correct 5-argument signature:
                # copy(src_buffer, src_rect, abyss_policy, dst_buffer, dst_rect)
                # Use CLAMP abyss policy (handles out-of-bounds by clamping to edges)
                Gegl.Buffer.copy(src_buffer, src_rect, Gegl.AbyssPolicy.CLAMP, dest_buffer, dst_rect)
                
                new_layer.update(0, 0, width, height)
                logger.debug("Copied pixel data using buffer copy with correct signature")
                
            except Exception as e:
                logger.debug(f"Could not copy pixel data using buffer: {e}")
                # Try alternative: Use edit-copy-visible
                try:
                    copy_proc = pdb.lookup_procedure("gimp-edit-copy-visible")
                    if copy_proc:
                        copy_config = copy_proc.create_config()
                        copy_config.set_property("image", loaded_image)
                        copy_result = copy_proc.run(copy_config)
                        
                        if copy_result and copy_result.length() > 0 and copy_result.index(0) == Gimp.PDBStatusType.SUCCESS:
                            # Paste to new layer
                            paste_proc = pdb.lookup_procedure("gimp-edit-paste")
                            if paste_proc:
                                paste_config = paste_proc.create_config()
                                paste_config.set_property("drawable", new_layer)
                                paste_config.set_property("floating", False)
                                paste_proc.run(paste_config)
                                new_layer.update(0, 0, width, height)
                                logger.debug("Copied layer using copy-visible/paste method")
                except Exception as e2:
                    logger.warning(f"Could not copy layer: {e2}")
            
            # Delete the temporary loaded image
            loaded_image.delete()
            
            return new_layer
            
        except Exception as e:
            logger.error(f"Alternative loading failed: {e}", exc_info=True)
            raise

    @staticmethod
    def _get_file_load_procedure(file_path):
        """
        Get the appropriate file-load procedure for a given file path.
        
        In GIMP 3.0, there are no generic 'file-load' procedures - instead,
        each file type has its own procedure (file-png-load, file-jpeg-load, etc.).
        
        Args:
            file_path: Path to the image file
            
        Returns:
            Procedure object, or None if not found
        """
        pdb = GimpBridge._get_pdb()
        
        # Get file extension
        ext = os.path.splitext(file_path)[1].lower().lstrip('.')
        if not ext:
            ext = 'png'  # Default to PNG
        
        # Map common extensions to procedure names
        ext_to_proc = {
            'png': 'file-png-load',
            'jpg': 'file-jpeg-load',
            'jpeg': 'file-jpeg-load',
            'gif': 'file-gif-load',
            'bmp': 'file-bmp-load',
            'tiff': 'file-tiff-load',
            'tif': 'file-tiff-load',
            'webp': 'file-webp-load',
        }
        
        proc_name = ext_to_proc.get(ext, 'file-png-load')  # Default to PNG
        
        procedure = pdb.lookup_procedure(proc_name)
        if not procedure:
            logger.warning(f"Could not find procedure '{proc_name}' for extension '{ext}', trying generic 'file-load'")
            # Try generic file-load as fallback (might not exist in GIMP 3.0)
            procedure = pdb.lookup_procedure("file-load")
        
        return procedure
    
    @staticmethod
    def create_selection_from_mask(image, mask_path):
        """
        Create a GIMP selection from a mask image file.
        
        SIMPLIFIED VERSION: Load mask as layer, then use color-based selection
        
        Args:
            image: GIMP image object
            mask_path: Path to mask image file (grayscale, white=selected)
        
        Returns:
            True if successful, False otherwise
        
        Raises:
            FileNotFoundError: If mask file doesn't exist
            RuntimeError: If selection creation fails
        """
        if not os.path.exists(mask_path):
            raise FileNotFoundError(f"Mask file not found: {mask_path}")
        
        if not image:
            raise ValueError("Invalid image object")
        
        # One undo group, so the whole operation (including the temporary
        # mask layer) is a single undo step; the mask layer is always removed.
        mask_layer = None
        image.undo_group_start()
        try:
            logger.info(f"Creating selection from mask: {mask_path}")
            pdb = GimpBridge._get_pdb()
            
            # SIMPLE APPROACH: Load mask as layer directly in the main image
            mask_layer = GimpBridge.load_image_as_layer(image, mask_path, "temp_mask")
            if not mask_layer:
                raise RuntimeError("Failed to load mask as layer")
            
            # Verify the mask layer has content by checking dimensions
            width = mask_layer.get_width()
            height = mask_layer.get_height()
            logger.debug(f"Mask layer dimensions: {width}x{height}")
            
            # METHOD 1: Use gimp-image-select-color to select white pixels
            try:
                select_color_proc = pdb.lookup_procedure("gimp-image-select-color")
                if select_color_proc:
                    config = select_color_proc.create_config()
                    config.set_property("image", image)
                    config.set_property("operation", Gimp.ChannelOps.REPLACE)
                    config.set_property("drawable", mask_layer)
                    
                    # Create white color
                    white_color = Gegl.Color.new("rgb(1.0, 1.0, 1.0)")
                    config.set_property("color", white_color)
                    
                    # Set threshold if property exists
                    try:
                        config.set_property("threshold", 10.0)
                    except:
                        logger.debug("threshold property not available")
                    
                    result = select_color_proc.run(config)
                    if result and result.length() > 0 and result.index(0) == Gimp.PDBStatusType.SUCCESS:
                        logger.info("Selection created via gimp-image-select-color")
                        return True
            except Exception as e:
                logger.debug(f"Color selection failed: {e}")
            
            # METHOD 2: Use gimp-image-select-contiguous-color (magic wand)
            try:
                select_contiguous_proc = pdb.lookup_procedure("gimp-image-select-contiguous-color")
                if select_contiguous_proc:
                    config = select_contiguous_proc.create_config()
                    config.set_property("image", image)
                    config.set_property("operation", Gimp.ChannelOps.REPLACE)
                    config.set_property("drawable", mask_layer)
                    
                    # Try to find a white pixel (start from top-left)
                    x, y = 0, 0
                    # Try a few locations if (0,0) is black
                    for test_x, test_y in [(0, 0), (width//2, height//2), (width-1, height-1)]:
                        if test_x < width and test_y < height:
                            x, y = test_x, test_y
                            break
                    
                    config.set_property("x", float(x))
                    config.set_property("y", float(y))
                    
                    # Set low threshold
                    try:
                        config.set_property("threshold", 10.0)
                    except:
                        pass
                    
                    result = select_contiguous_proc.run(config)
                    if result and result.length() > 0 and result.index(0) == Gimp.PDBStatusType.SUCCESS:
                        logger.info("Selection created via contiguous color")
                        return True
            except Exception as e:
                logger.debug(f"Contiguous color selection failed: {e}")
            
            # METHOD 3: Convert layer to channel and load as selection
            try:
                layer_to_channel_proc = pdb.lookup_procedure("gimp-layer-to-channel")
                if layer_to_channel_proc:
                    channel_config = layer_to_channel_proc.create_config()
                    channel_config.set_property("layer", mask_layer)
                    channel_result = layer_to_channel_proc.run(channel_config)
                    
                    if channel_result and channel_result.length() > 0:
                        channel = channel_result.index(0)
                        if channel:
                            load_channel_proc = pdb.lookup_procedure("gimp-selection-load")
                            if load_channel_proc:
                                load_config = load_channel_proc.create_config()
                                load_config.set_property("image", image)
                                load_config.set_property("channel", channel)
                                load_result = load_channel_proc.run(load_config)
                                
                                # Remove the channel
                                try:
                                    delete_proc = pdb.lookup_procedure("gimp-item-delete")
                                    if delete_proc:
                                        delete_config = delete_proc.create_config()
                                        delete_config.set_property("item", channel)
                                        delete_proc.run(delete_config)
                                except Exception as e:
                                    logger.debug(f"Could not delete channel: {e}")
                                
                                if load_result and load_result.length() > 0 and load_result.index(0) == Gimp.PDBStatusType.SUCCESS:
                                    logger.info("Selection created via channel method")
                                    return True
            except Exception as e:
                logger.debug(f"Channel method failed: {e}")
            
            # If we get here, all methods failed
            raise RuntimeError("All selection creation methods failed")
            
        except Exception as e:
            error_msg = f"Failed to create selection from mask: {e}"
            logger.error(error_msg, exc_info=True)
            raise RuntimeError(error_msg) from e
        finally:
            if mask_layer is not None:
                image.remove_layer(mask_layer)
            image.undo_group_end()
    
    @staticmethod
    def _create_selection_via_separate_image(image, mask_path):
        """
        Create selection by loading mask into separate image and copying selection.
        This is more reliable because it doesn't require the mask layer to be added to the main image.
        """
        pdb = GimpBridge._get_pdb()
        
        # Load mask as a separate image using file-type-specific procedure
        load_proc = GimpBridge._get_file_load_procedure(mask_path)
        if not load_proc:
            raise RuntimeError(f"Could not find file-load procedure for: {mask_path}")
        
        load_config = load_proc.create_config()
        load_config.set_property("run-mode", Gimp.RunMode.NONINTERACTIVE)
        gio_file = Gio.File.new_for_path(mask_path)
        load_config.set_property("file", gio_file)
        
        load_result = load_proc.run(load_config)
        if not load_result or load_result.length() == 0:
            raise RuntimeError("Failed to load mask image")
        
        # In GIMP 3.0, file-load procedures return (status, image)
        status = load_result.index(0)
        if status != Gimp.PDBStatusType.SUCCESS:
            raise RuntimeError(f"Failed to load mask image: status={status}")
        
        # Get the image from the second index
        if load_result.length() < 2:
            raise RuntimeError("Load result missing image")
        mask_image = load_result.index(1)
        if not mask_image:
            raise RuntimeError("No mask image returned from load")
        
        # Get the first layer of the mask image
        mask_layers_result = mask_image.get_layers()
        if isinstance(mask_layers_result, tuple) and len(mask_layers_result) > 0:
            mask_layers = mask_layers_result[0] if len(mask_layers_result[0]) > 0 else []
        else:
            mask_layers = mask_layers_result if isinstance(mask_layers_result, list) else []
        
        if not mask_layers or len(mask_layers) == 0:
            mask_image.delete()
            raise RuntimeError("Mask image has no layers")
        
        mask_layer = mask_layers[0]
        
        # PRIMARY APPROACH: Copy mask layer to main image as temporary layer, then create selection
        # This avoids the drawables array issue by working within the same image
        logger.debug("Attempting to copy mask layer to main image and create selection")
        try:
            # Get mask layer dimensions
            mask_width = mask_layer.get_width()
            mask_height = mask_layer.get_height()
            
            # Determine the correct layer type based on main image
            base_type = image.get_base_type()
            if base_type == Gimp.ImageBaseType.RGB:
                layer_type = Gimp.ImageType.RGBA_IMAGE  # RGB with alpha
            elif base_type == Gimp.ImageBaseType.GRAY:
                layer_type = Gimp.ImageType.GRAYA_IMAGE  # Grayscale with alpha
            else:
                layer_type = Gimp.ImageType.RGBA_IMAGE  # Default to RGB
            
            # Create a temporary layer in the main image with the mask data
            temp_layer = Gimp.Layer.new(
                image,
                "temp_mask_selection",
                mask_width,
                mask_height,
                layer_type,
                100.0,
                Gimp.LayerMode.NORMAL
            )
            image.insert_layer(temp_layer, None, 0)
            
            # Copy pixel data from mask layer to temp layer
            # Use the load_image_as_layer method which handles copying properly
            try:
                # Save mask layer to temp file, then load it into main image
                import tempfile
                temp_mask_file = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
                temp_mask_path = temp_mask_file.name
                temp_mask_file.close()
                
                # Export mask layer to temp file
                export_proc = pdb.lookup_procedure("file-png-export")
                if export_proc:
                    export_config = export_proc.create_config()
                    export_config.set_property("run-mode", Gimp.RunMode.NONINTERACTIVE)
                    export_config.set_property("image", mask_image)
                    export_config.set_property("file", Gio.File.new_for_path(temp_mask_path))
                    export_result = export_proc.run(export_config)
                    
                    if export_result and export_result.length() > 0 and export_result.index(0) == Gimp.PDBStatusType.SUCCESS:
                        # Load the mask file as a layer in the main image
                        loaded_layer = GimpBridge.load_image_as_layer(image, temp_mask_path, "temp_mask_selection")
                        if loaded_layer:
                            # Remove the temp layer we created earlier
                            try:
                                remove_proc = pdb.lookup_procedure("gimp-image-remove-layer")
                                if remove_proc:
                                    remove_config = remove_proc.create_config()
                                    remove_config.set_property("image", image)
                                    remove_config.set_property("layer", temp_layer)
                                    remove_proc.run(remove_config)
                            except:
                                pass
                            
                            # Use the loaded layer instead
                            temp_layer = loaded_layer
                            logger.debug("Loaded mask file as layer in main image")
                            
                            # Clean up temp file
                            try:
                                os.unlink(temp_mask_path)
                            except:
                                pass
                        else:
                            raise RuntimeError("Failed to load mask file as layer")
                    else:
                        raise RuntimeError("Failed to export mask layer")
                else:
                    raise RuntimeError("file-png-export procedure not found")
            except Exception as e:
                logger.debug(f"File-based copy failed: {e}, trying direct buffer access")
                # Fallback: try direct buffer access
                try:
                    src_buffer = mask_layer.get_buffer()
                    dest_buffer = temp_layer.get_buffer()
                    # Try using Gegl.Buffer.get() and set()
                    pixel_data = src_buffer.get(0, 0, mask_width, mask_height)
                    if pixel_data:
                        dest_buffer.set(0, 0, mask_width, mask_height, pixel_data)
                        temp_layer.update(0, 0, mask_width, mask_height)
                        logger.debug("Copied mask using direct buffer access")
                    else:
                        raise RuntimeError("Could not get pixel data")
                except Exception as e2:
                    logger.debug(f"Direct buffer access also failed: {e2}")
                    # Remove temp layer and raise
                    try:
                        remove_proc = pdb.lookup_procedure("gimp-image-remove-layer")
                        if remove_proc:
                            remove_config = remove_proc.create_config()
                            remove_config.set_property("image", image)
                            remove_config.set_property("layer", temp_layer)
                            remove_proc.run(remove_config)
                    except:
                        pass
                    raise
            
            # Now create selection from the temp layer in the main image
            # Try multiple approaches to create the selection
            
            # APPROACH 1: Convert layer to channel, then load channel as selection
            try:
                layer_to_channel_proc = pdb.lookup_procedure("gimp-layer-to-channel")
                if layer_to_channel_proc:
                    channel_config = layer_to_channel_proc.create_config()
                    channel_config.set_property("layer", temp_layer)
                    channel_result = layer_to_channel_proc.run(channel_config)
                    
                    if channel_result and channel_result.length() > 0:
                        channel = channel_result.index(0)
                        if channel:
                            # Load channel as selection
                            load_channel_proc = pdb.lookup_procedure("gimp-selection-load")
                            if load_channel_proc:
                                load_config = load_channel_proc.create_config()
                                load_config.set_property("image", image)
                                load_config.set_property("channel", channel)
                                load_result = load_channel_proc.run(load_config)
                                
                                # Clean up mask image
                                mask_image.delete()
                                
                                # Remove temp layer
                                try:
                                    remove_proc = pdb.lookup_procedure("gimp-image-remove-layer")
                                    if remove_proc:
                                        remove_config = remove_proc.create_config()
                                        remove_config.set_property("image", image)
                                        remove_config.set_property("layer", temp_layer)
                                        remove_proc.run(remove_config)
                                except Exception as e:
                                    logger.debug(f"Could not remove temp layer: {e}")
                                
                                if load_result and load_result.length() > 0:
                                    if load_result.index(0) == Gimp.PDBStatusType.SUCCESS:
                                        logger.info(f"Successfully created selection from mask via channel: {mask_path}")
                                        return True
                                    else:
                                        logger.debug(f"Selection load failed with status: {load_result.index(0)}")
            except Exception as e:
                logger.debug(f"Channel-based selection failed: {e}")
            
            # APPROACH 2: Use gimp-image-select-item (fallback)
            try:
                select_item_proc = pdb.lookup_procedure("gimp-image-select-item")
                if select_item_proc:
                    select_config = select_item_proc.create_config()
                    select_config.set_property("image", image)
                    select_config.set_property("operation", Gimp.ChannelOps.REPLACE)
                    select_config.set_property("item", temp_layer)
                    select_result = select_item_proc.run(select_config)
                    
                    # Clean up mask image first (we don't need it anymore)
                    mask_image.delete()
                    
                    if select_result and select_result.length() > 0:
                        if select_result.index(0) == Gimp.PDBStatusType.SUCCESS:
                            logger.debug("Selection created successfully via select-item, keeping temp layer visible")
                            # Don't remove the temp layer immediately - let user see it
                            # They can remove it manually if needed
                            logger.info(f"Successfully created selection from mask: {mask_path}")
                            logger.debug("Note: Temporary mask layer left in image for reference")
                            return True
                        else:
                            logger.debug(f"Selection creation failed with status: {select_result.index(0)}")
            except Exception as e:
                logger.debug(f"Select-item approach failed: {e}")
            
            # If both approaches failed, clean up
            mask_image.delete()
            try:
                remove_proc = pdb.lookup_procedure("gimp-image-remove-layer")
                if remove_proc:
                    remove_config = remove_proc.create_config()
                    remove_config.set_property("image", image)
                    remove_config.set_property("layer", temp_layer)
                    remove_proc.run(remove_config)
            except:
                pass
        except Exception as e:
            logger.debug(f"Layer copy approach failed: {e}", exc_info=True)
            # Clean up on failure
            try:
                mask_image.delete()
            except:
                pass
        
        # Fallback: Try copy/paste with tuple format for drawables
        # Select white pixels in mask first
        select_color_proc = pdb.lookup_procedure("gimp-image-select-color")
        if select_color_proc:
            try:
                select_config = select_color_proc.create_config()
                select_config.set_property("image", mask_image)
                select_config.set_property("operation", Gimp.ChannelOps.REPLACE)
                select_config.set_property("drawable", mask_layer)
                white_color = Gegl.Color.new("rgb(1.0, 1.0, 1.0)")
                select_config.set_property("color", white_color)
                try:
                    select_config.set_property("threshold", 10.0)
                except:
                    pass
                select_color_proc.run(select_config)
            except:
                # Fallback to select all
                select_all_proc = pdb.lookup_procedure("gimp-image-select-all")
                if select_all_proc:
                    select_all_config = select_all_proc.create_config()
                    select_all_config.set_property("image", mask_image)
                    select_all_config.set_property("operation", Gimp.ChannelOps.REPLACE)
                    select_all_proc.run(select_all_config)
        
        # FALLBACK: Try copy/paste (has known issues with drawables array format)
        logger.debug("Attempting copy/paste approach (fallback method)")
        
        # Validate mask_layer is still available
        if not mask_layer:
            logger.error("mask_layer is None or invalid - cannot proceed with copy/paste")
            mask_image.delete()
            raise RuntimeError("Mask layer not available for copy/paste")
        
        logger.debug(f"mask_layer type: {type(mask_layer)}, value: {mask_layer}")
        copy_proc = pdb.lookup_procedure("gimp-edit-copy")
        if copy_proc:
            try:
                copy_config = copy_proc.create_config()
                # GIMP 3.0 needs GimpCoreObjectArray - try list format
                # Note: This may fail due to array conversion issues
                drawables_array = [mask_layer]
                logger.debug(f"Created drawables_array with {len(drawables_array)} item(s), first item type: {type(drawables_array[0]) if drawables_array else 'N/A'}")
                copy_config.set_property("drawables", drawables_array)
                copy_result = copy_proc.run(copy_config)
                
                if copy_result and copy_result.length() > 0 and copy_result.index(0) == Gimp.PDBStatusType.SUCCESS:
                    # Paste to main image
                    paste_proc = pdb.lookup_procedure("gimp-edit-paste")
                    if paste_proc:
                        paste_config = paste_proc.create_config()
                        paste_config.set_property("image", image)
                        paste_config.set_property("floating", False)
                        paste_result = paste_proc.run(paste_config)
                        
                        mask_image.delete()
                        
                        if paste_result and paste_result.length() > 0:
                            if paste_result.index(0) == Gimp.PDBStatusType.SUCCESS:
                                logger.info(f"Successfully created selection from mask: {mask_path}")
                                return True
            except Exception as e:
                logger.debug(f"Copy-paste failed: {e}")
        
        # Clean up and fail
        mask_image.delete()
        raise RuntimeError("All selection creation methods failed")
