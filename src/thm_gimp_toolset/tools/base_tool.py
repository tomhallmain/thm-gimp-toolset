"""
Base abstract class for all AI tools in the toolset.

This module provides a consistent interface and common functionality
for all AI-powered tools in the GIMP toolset.
"""

from abc import ABC, abstractmethod
import tempfile
import os
import shutil
import datetime
from pathlib import Path
from gi.repository import Gimp, GObject, GLib

from ..utils.logging_setup import get_logger
from ..utils.translations import _
from ..plugin.worker_interface import DEFAULT_TIMEOUT_SECONDS, WorkerInterface

logger = get_logger("tools.base_tool")


class ToolUserError(Exception):
    """
    A failure whose title and message are written for the user. BaseTool.run
    shows it as the run's only dialog; other exceptions get a generic error
    dialog. NONINTERACTIVE runs show no dialogs.
    """

    def __init__(self, title, message):
        super().__init__(message)
        self.title = title
        self.message = message


class BaseTool(ABC):
    """Abstract base class for all AI tools in the toolset."""

    # Start of the error message for unexpected failures in _process.
    failure_prefix = _("AI processing failed")
    # Seconds the default _process lets the worker subprocess run.
    WORKER_TIMEOUT_SECONDS = DEFAULT_TIMEOUT_SECONDS
    # Export only the selected layer (at its own size), not the visible image.
    EXPORT_SELECTED_LAYER = False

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

    def _get_worker_tool_name(self):
        """
        Get the tool name for worker subprocess.
        Converts class name like "TextSelectTool" to "text_select".
        
        Returns:
            Tool name string for worker interface
        """
        class_name = self.__class__.__name__
        # Convert CamelCase to snake_case
        import re
        s1 = re.sub('(.)([A-Z][a-z]+)', r'\1_\2', class_name)
        tool_name = re.sub('([a-z0-9])([A-Z])', r'\1_\2', s1).lower()
        # Remove "_tool" suffix if present (e.g., "text_select_tool" -> "text_select")
        if tool_name.endswith("_tool"):
            tool_name = tool_name[:-5]
        return tool_name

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
        logger.info(_("{0}.run() called - run_mode: {1}, n_drawables: {2}").format(tool_name, run_mode, n_drawables))
        
        if run_mode == Gimp.RunMode.INTERACTIVE:
            # Show tool-specific dialog
            logger.debug(_("{0}: Showing interactive dialog").format(tool_name))
            parameters = self.create_dialog(
                procedure, run_mode, image, n_drawables, drawables
            )
            if not parameters:
                logger.info(_("{0}: User cancelled dialog").format(tool_name))
                return procedure.new_return_values(
                    Gimp.PDBStatusType.CANCEL, GLib.Error()
                )
            logger.debug(_("{0}: Dialog returned parameters: {1}").format(tool_name, parameters))
            self._store_in_config(args, parameters)
        else:
            # Non-interactive mode (scripting)
            logger.debug(_("{0}: Non-interactive mode, parsing args").format(tool_name))
            parameters = self._parse_args(args)

        # Validate inputs
        if not image or n_drawables == 0 or not drawables:
            logger.error(_("{0}: Invalid inputs - image: {1}, n_drawables: {2}").format(tool_name, image, n_drawables))
            error = GLib.Error.new_literal(
                Gimp.PDBStatusType.CALLING_ERROR, _("Invalid image or drawable"), 0
            )
            return procedure.new_return_values(
                Gimp.PDBStatusType.CALLING_ERROR, error
            )

        # A NONINTERACTIVE caller (a script, possibly headless) gets the error
        # in the return values; a modal dialog there would block the call.
        show_dialogs = run_mode != Gimp.RunMode.NONINTERACTIVE
        try:
            self._process(image, drawables, parameters)
        except ToolUserError as e:
            logger.error("{0}: {1}: {2}".format(tool_name, e.title, e.message))
            if show_dialogs:
                self._show_message(e.title, e.message)
            error = GLib.Error.new_literal(
                Gimp.PDBStatusType.EXECUTION_ERROR, e.message, 0
            )
            return procedure.new_return_values(
                Gimp.PDBStatusType.EXECUTION_ERROR, error
            )
        except Exception as e:
            error_msg = "{0}: {1}".format(self.failure_prefix, e)
            logger.error("{0}: {1}".format(tool_name, error_msg), exc_info=True)
            if show_dialogs:
                self._show_error(error_msg)
            error = GLib.Error.new_literal(
                Gimp.PDBStatusType.EXECUTION_ERROR, error_msg, 0
            )
            return procedure.new_return_values(
                Gimp.PDBStatusType.EXECUTION_ERROR, error
            )

        logger.info(_("{0}: Tool execution completed successfully").format(tool_name))
        return procedure.new_return_values(Gimp.PDBStatusType.SUCCESS, GLib.Error())

    def _process(self, image, drawables, parameters):
        """
        Do the tool's work. Raise ``ToolUserError`` for failures with a
        user-facing message; any other exception is reported as a failure.

        This default exports the layer, runs the worker subprocess, and
        passes its outputs to ``_load_results_to_gimp``. Tools that work
        inside GIMP override it.
        """
        tool_name = self.__class__.__name__
        with tempfile.TemporaryDirectory() as tmpdir:
            logger.debug(_("{0}: Created temporary directory: {1}").format(tool_name, tmpdir))
            # Save current layer to temp file
            logger.debug(_("{0}: Saving layer to temporary file").format(tool_name))
            # _load_results_to_gimp may need the source layer, e.g. its position.
            self.drawable = drawables[0]
            image_path = self._save_layer_to_temp(image, drawables[0], tmpdir)
            logger.debug(_("{0}: Layer saved to: {1}").format(tool_name, image_path))

            # Validate image file was created and is not blank
            if not os.path.exists(image_path):
                raise RuntimeError(_("Failed to create temporary image file"))

            # Validate the saved image is not blank before sending to worker
            from ..plugin.gimp_bridge import GimpBridge
            if not GimpBridge._validate_saved_image(image_path):
                raise RuntimeError(
                    _("Failed to save layer: The saved image appears to be blank. This may indicate an issue with layer copying or export.")
                )

            # Copy input image to debug directory for inspection
            try:
                # Get project root (assuming we're in src/thm_gimp_toolset/tools/)
                project_root = Path(__file__).parent.parent.parent.parent
                debug_dir = project_root / "debug" / "input_images"
                debug_dir.mkdir(parents=True, exist_ok=True)

                # Create a unique filename with timestamp
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                debug_image_path = debug_dir / f"input_{timestamp}.png"

                # Copy the input image file
                shutil.copy2(image_path, debug_image_path)
                logger.info(_("Debug: Copied input image to {0}").format(debug_image_path))
            except Exception as e:
                logger.debug(_("Could not copy input image to debug directory: {0}").format(e))

            # Run AI processing in subprocess
            logger.info(_("{0}: Starting AI processing with parameters: {1}").format(tool_name, parameters))

            # Get tool name for worker (e.g., "text_select" from "TextSelectTool")
            worker_tool_name = self._get_worker_tool_name()

            # Run tool in isolated subprocess
            output_files = WorkerInterface.run_tool_in_subprocess(
                tool_name=worker_tool_name,
                input_file=image_path,
                parameters=parameters,
                output_dir=tmpdir,
                timeout=self.WORKER_TIMEOUT_SECONDS,
            )
            logger.debug(_("{0}: Processing complete, output files: {1}").format(tool_name, output_files))

            # Validate process() returned results
            if not output_files:
                raise RuntimeError(_("Processing returned no results"))

            if not isinstance(output_files, dict):
                raise RuntimeError(_("Processing returned invalid result format"))

            # Load results back into GIMP
            logger.debug(_("{0}: Loading results back into GIMP").format(tool_name))
            self._load_results_to_gimp(image, output_files)
            logger.info(_("{0}: Successfully loaded results into GIMP").format(tool_name))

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
        save = GimpBridge.save_drawable_only if self.EXPORT_SELECTED_LAYER else GimpBridge.save_layer_to_file
        success = save(image, drawable, temp_path)

        if not success:
            raise RuntimeError(_("Failed to save layer to temporary file: {0}").format(temp_path))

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
            raise RuntimeError(_("No output files to load"))

    def _parse_args(self, args):
        """
        Parse arguments for non-interactive mode.

        Args:
            args: Procedure arguments

        Returns:
            Dictionary of parameters
        """
        parameters = self.get_default_values()
        if args is None:
            return parameters
        for name in self.get_properties():
            try:
                parameters[name] = args.get_property(name)
            except Exception as e:
                logger.debug(_("No config value for '{0}', using the default: {1}").format(name, e))
        return parameters

    def _store_in_config(self, config, parameters):
        """
        Write dialog values into the procedure config, so GIMP's stored last
        values (used by Repeat Last) match what the user chose.
        """
        if config is None:
            return
        for name in self.get_properties():
            if name in parameters:
                try:
                    config.set_property(name, parameters[name])
                except Exception as e:
                    logger.debug(_("Could not store '{0}' in the procedure config: {1}").format(name, e))

    def _show_error(self, message):
        """
        Show error dialog to user.

        Args:
            message: Error message to display
        """
        from ..plugin.dialog_manager import DialogManager

        DialogManager.show_error_dialog(_("Error"), message)

    def _show_message(self, title, message):
        """Show an informational dialog to the user."""
        from ..plugin.dialog_manager import DialogManager

        DialogManager.show_info_dialog(title, message)

