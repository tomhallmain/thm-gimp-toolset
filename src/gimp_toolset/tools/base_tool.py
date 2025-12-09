"""
Base abstract class for all AI tools in the toolset.

This module provides a consistent interface and common functionality
for all AI-powered tools in the GIMP toolset.
"""

from abc import ABC, abstractmethod
import tempfile
import os
from gi.repository import Gimp, GObject, GLib

from ..utils.logging_setup import get_logger

logger = get_logger("tools.base_tool")


class BaseAITool(ABC):
    """Abstract base class for all AI tools in the toolset."""

    @abstractmethod
    def get_properties(self):
        """
        Return GObject properties for this tool's UI.

        Returns:
            Dictionary mapping property names to GObject property definitions
        """
        pass

    @abstractmethod
    def get_default_values(self):
        """
        Return default values for this tool's parameters.

        Returns:
            Dictionary mapping parameter names to default values
        """
        pass

    @abstractmethod
    def create_dialog(self, procedure, run_mode, image, n_drawables, drawables):
        """
        Create and show tool-specific dialog.

        Args:
            procedure: GIMP procedure object
            run_mode: GIMP run mode
            image: GIMP image object
            n_drawables: Number of drawables
            drawables: List of drawable objects

        Returns:
            Dictionary of parameters from dialog, or None if cancelled
        """
        pass

    @abstractmethod
    def process(self, image_path, parameters, output_dir):
        """
        Execute the AI processing.

        Args:
            image_path: Path to input image file
            parameters: Dictionary of tool-specific parameters
            output_dir: Directory to save output files

        Returns:
            Dictionary mapping output type names to file paths
        """
        pass

    def run(self, procedure, run_mode, image, n_drawables, drawables, args, data):
        """
        Main execution flow - same for all tools.

        Args:
            procedure: GIMP procedure object
            run_mode: GIMP run mode
            image: GIMP image object
            n_drawables: Number of drawables
            drawables: List of drawable objects
            args: Procedure arguments
            data: Procedure data

        Returns:
            GIMP procedure return values
        """
        tool_name = self.__class__.__name__
        logger.info(f"{tool_name}.run() called - run_mode: {run_mode}, n_drawables: {n_drawables}")
        
        if run_mode == Gimp.RunMode.INTERACTIVE:
            # Show tool-specific dialog
            logger.debug(f"{tool_name}: Showing interactive dialog")
            parameters = self.create_dialog(
                procedure, run_mode, image, n_drawables, drawables
            )
            if not parameters:
                logger.info(f"{tool_name}: User cancelled dialog")
                return procedure.new_return_values(
                    Gimp.PDBStatusType.CANCEL, GLib.Error()
                )
            logger.debug(f"{tool_name}: Dialog returned parameters: {parameters}")
        else:
            # Non-interactive mode (scripting)
            logger.debug(f"{tool_name}: Non-interactive mode, parsing args")
            parameters = self._parse_args(args)

        # Validate inputs
        if not image or n_drawables == 0 or not drawables:
            logger.error(f"{tool_name}: Invalid inputs - image: {image}, n_drawables: {n_drawables}")
            error = GLib.Error.new_literal(
                Gimp.PDBStatusType.CALLING_ERROR, "Invalid image or drawable", 0
            )
            return procedure.new_return_values(
                Gimp.PDBStatusType.CALLING_ERROR, error
            )

        # Create temporary workspace
        with tempfile.TemporaryDirectory() as tmpdir:
            logger.debug(f"{tool_name}: Created temporary directory: {tmpdir}")
            try:
                # Save current layer to temp file
                logger.debug(f"{tool_name}: Saving layer to temporary file")
                image_path = self._save_layer_to_temp(image, drawables[0], tmpdir)
                logger.debug(f"{tool_name}: Layer saved to: {image_path}")

                # Validate image file was created
                if not os.path.exists(image_path):
                    raise RuntimeError("Failed to create temporary image file")

                # Run AI processing
                logger.info(f"{tool_name}: Starting AI processing with parameters: {parameters}")
                output_files = self.process(image_path, parameters, tmpdir)
                logger.debug(f"{tool_name}: Processing complete, output files: {output_files}")

                # Validate process() returned results
                if not output_files:
                    raise RuntimeError("Processing returned no results")

                if not isinstance(output_files, dict):
                    raise RuntimeError("Processing returned invalid result format")

                # Load results back into GIMP
                logger.debug(f"{tool_name}: Loading results back into GIMP")
                self._load_results_to_gimp(image, output_files)
                logger.info(f"{tool_name}: Successfully loaded results into GIMP")

            except Exception as e:
                error_msg = f"AI processing failed: {str(e)}"
                logger.error(f"{tool_name}: {error_msg}", exc_info=True)
                self._show_error(error_msg)
                error = GLib.Error.new_literal(
                    Gimp.PDBStatusType.EXECUTION_ERROR, error_msg, 0
                )
                return procedure.new_return_values(
                    Gimp.PDBStatusType.EXECUTION_ERROR, error
                )

        logger.info(f"{tool_name}: Tool execution completed successfully")
        return procedure.new_return_values(Gimp.PDBStatusType.SUCCESS, GLib.Error())

    def _save_layer_to_temp(self, image, drawable, tmpdir):
        """
        Save layer to temporary PNG file.

        Args:
            image: GIMP image object
            drawable: GIMP drawable object
            tmpdir: Temporary directory path

        Returns:
            Path to saved temporary file
        """
        from ..plugin.gimp_bridge import GimpBridge

        temp_path = os.path.join(tmpdir, "input_layer.png")
        success = GimpBridge.save_layer_to_file(image, drawable, temp_path)

        if not success:
            raise RuntimeError(f"Failed to save layer to temporary file: {temp_path}")

        return temp_path

    def _load_results_to_gimp(self, image, output_files):
        """
        Load processed files back as GIMP layers.

        Args:
            image: GIMP image object
            output_files: Dictionary mapping output types to file paths

        Raises:
            RuntimeError: If loading fails
        """
        # Base implementation does nothing - subclasses must override
        # This ensures tools explicitly implement their loading logic
        if not output_files:
            raise RuntimeError("No output files to load")

    def _parse_args(self, args):
        """
        Parse arguments for non-interactive mode.

        Args:
            args: Procedure arguments

        Returns:
            Dictionary of parameters
        """
        # TODO: Implement argument parsing
        # For now, return default values
        return self.get_default_values()

    def _show_error(self, message):
        """
        Show error dialog to user.

        Args:
            message: Error message to display
        """
        from ..plugin.dialog_manager import DialogManager

        DialogManager.show_error_dialog("Error", message)

