"""
Dialog management utilities for tool-specific UIs.

This module provides helper functions for creating consistent dialogs
across all tools in the toolset using GIMP's Gtk-based dialog API.
"""

from gi.repository import Gtk, GObject, Gimp

from ..utils.translations import _

# Ensure Gtk is initialized (GIMP usually does this, but be safe)
if not Gtk.init_check()[0]:
    Gtk.init([])


class DialogManager:
    """Manages dialog creation and interaction for tools."""

    @staticmethod
    def create_parameter_dialog(
        title,
        properties,
        default_values,
        parent_window=None,
        select_options=None,
        linked_fields=None,
    ):
        """
        Create a dialog with multiple parameters based on property definitions.

        Args:
            title: Dialog window title
            properties: Dictionary mapping parameter names to GObject property definitions
            default_values: Dictionary mapping parameter names to default values
            parent_window: Optional parent Gtk window
            select_options: Optional dict mapping param names to select values
            linked_fields: Optional dict for source->target field updates

        Returns:
            Dictionary of parameter values, or None if cancelled
        """
        # Create dialog window
        dialog = Gtk.Dialog(
            title=title,
            parent=parent_window,
            modal=True,
            destroy_with_parent=True,
        )

        # Add buttons
        dialog.add_button(_("_Cancel"), Gtk.ResponseType.CANCEL)
        dialog.add_button(_("_OK"), Gtk.ResponseType.OK)

        # Get content area
        content_area = dialog.get_content_area()
        content_area.set_spacing(12)
        content_area.set_margin_start(12)
        content_area.set_margin_end(12)
        content_area.set_margin_top(12)
        content_area.set_margin_bottom(12)

        # Create a grid for layout
        grid = Gtk.Grid()
        grid.set_column_spacing(12)
        grid.set_row_spacing(8)
        content_area.pack_start(grid, True, True, 0)

        # Store widgets to retrieve values later
        widgets = {}
        select_options = select_options or {}
        linked_fields = linked_fields or {}

        row = 0
        for param_name, param_def in properties.items():
            # Extract property definition components
            # Format: (type, name, description, default, ...)
            param_type = param_def[0]
            param_label = param_def[1]
            param_desc = param_def[2] if len(param_def) > 2 else ""
            param_default = default_values.get(param_name, param_def[3] if len(param_def) > 3 else None)

            # Create label
            label = Gtk.Label(label=param_label)
            label.set_halign(Gtk.Align.START)
            label.set_valign(Gtk.Align.CENTER)
            grid.attach(label, 0, row, 1, 1)

            # Create widget based on type
            if param_type == str and param_name not in select_options:
                # Text entry
                entry = Gtk.Entry()
                entry.set_text(str(param_default) if param_default else "")
                entry.set_hexpand(True)
                if param_desc:
                    entry.set_tooltip_text(param_desc)
                grid.attach(entry, 1, row, 1, 1)
                widgets[param_name] = entry

            elif param_type == float:
                # Scale (slider) for float values
                # Extract min, max, step from param_def if available
                min_val = param_def[4] if len(param_def) > 4 else 0.0
                max_val = param_def[5] if len(param_def) > 5 else 1.0
                step = param_def[6] if len(param_def) > 6 else 0.01

                adjustment = Gtk.Adjustment(
                    value=param_default if param_default is not None else min_val,
                    lower=min_val,
                    upper=max_val,
                    step_increment=step,
                    page_increment=step * 10,
                )
                scale = Gtk.Scale(orientation=Gtk.Orientation.HORIZONTAL, adjustment=adjustment)
                scale.set_digits(2)
                scale.set_hexpand(True)
                if param_desc:
                    scale.set_tooltip_text(param_desc)

                # Add value label
                value_label = Gtk.Label(label=f"{param_default:.2f}" if param_default is not None else "0.00")
                value_label.set_margin_start(8)

                # Update label when scale changes
                def on_scale_value_changed(scale, label):
                    label.set_text(f"{scale.get_value():.2f}")

                scale.connect("value-changed", on_scale_value_changed, value_label)

                # Container for scale and label
                scale_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
                scale_box.pack_start(scale, True, True, 0)
                scale_box.pack_start(value_label, False, False, 0)
                grid.attach(scale_box, 1, row, 1, 1)
                widgets[param_name] = scale

            elif param_type == int:
                # Spin button: integer ranges such as seeds are too wide for a slider
                min_val = param_def[4] if len(param_def) > 4 else 0
                max_val = param_def[5] if len(param_def) > 5 else 100
                step = param_def[6] if len(param_def) > 6 else 1
                adjustment = Gtk.Adjustment(
                    value=param_default if param_default is not None else min_val,
                    lower=min_val,
                    upper=max_val,
                    step_increment=step,
                    page_increment=step * 10,
                )
                spin = Gtk.SpinButton(adjustment=adjustment, digits=0)
                spin.set_numeric(True)
                spin.set_hexpand(True)
                if param_desc:
                    spin.set_tooltip_text(param_desc)
                grid.attach(spin, 1, row, 1, 1)
                widgets[param_name] = spin

            elif param_type == bool:
                # Check button
                check = Gtk.CheckButton(label="")
                check.set_active(param_default if param_default is not None else False)
                if param_desc:
                    check.set_tooltip_text(param_desc)
                grid.attach(check, 1, row, 1, 1)
                widgets[param_name] = check

            elif param_type == "select" or (param_type == str and param_name in select_options):
                # Dropdown for pre-defined string options: dialog-only "select"
                # entries, or a str parameter restricted to a fixed set of values
                combo = Gtk.ComboBoxText()
                options = select_options.get(param_name, [])
                for option in options:
                    option_text = str(option)
                    combo.append(option_text, option_text)

                default_text = str(param_default) if param_default is not None else ""
                if options:
                    combo.set_active_id(default_text)
                    if combo.get_active() < 0:
                        combo.set_active(0)
                if param_desc:
                    combo.set_tooltip_text(param_desc)
                combo.set_hexpand(True)
                grid.attach(combo, 1, row, 1, 1)
                widgets[param_name] = combo

            else:
                # Fallback: text entry for unknown types
                entry = Gtk.Entry()
                entry.set_text(str(param_default) if param_default else "")
                entry.set_hexpand(True)
                grid.attach(entry, 1, row, 1, 1)
                widgets[param_name] = entry

            row += 1

        # Wire field-link behavior after all widgets are created.
        # Example use: selecting a history dropdown value populates text entry.
        for source_name, link_config in linked_fields.items():
            source_widget = widgets.get(source_name)
            if not isinstance(source_widget, Gtk.ComboBoxText):
                continue

            target_name = link_config.get("target")
            ignore_empty = bool(link_config.get("ignore_empty", True))
            target_widget = widgets.get(target_name)
            if not isinstance(target_widget, Gtk.Entry):
                continue

            def on_combo_changed(combo, entry_widget, skip_empty):
                selected = combo.get_active_id()
                if selected is None:
                    selected = combo.get_active_text() or ""
                if skip_empty and not selected:
                    return
                entry_widget.set_text(selected)

            source_widget.connect(
                "changed",
                on_combo_changed,
                target_widget,
                ignore_empty,
            )

        # Show all widgets
        grid.show_all()
        content_area.show_all()

        # Run dialog
        response = dialog.run()
        result = None

        if response == Gtk.ResponseType.OK:
            # Collect values from widgets
            result = {}
            for param_name, widget in widgets.items():
                # Before Entry: Gtk.SpinButton is an Entry subclass.
                if isinstance(widget, Gtk.SpinButton):
                    result[param_name] = widget.get_value_as_int()
                elif isinstance(widget, Gtk.Entry):
                    result[param_name] = widget.get_text()
                elif isinstance(widget, Gtk.Scale):
                    result[param_name] = widget.get_value()
                elif isinstance(widget, Gtk.CheckButton):
                    result[param_name] = widget.get_active()
                elif isinstance(widget, Gtk.ComboBoxText):
                    selected = widget.get_active_id()
                    if selected is None:
                        selected = widget.get_active_text() or ""
                    result[param_name] = selected
                else:
                    # Fallback
                    result[param_name] = str(widget)

        dialog.destroy()
        return result

    @staticmethod
    def create_text_input_dialog(title, message, default_value="", parent_window=None):
        """
        Create a simple text input dialog.

        Args:
            title: Dialog window title
            message: Prompt message
            default_value: Default text value
            parent_window: Optional parent Gtk window

        Returns:
            User input string, or None if cancelled
        """
        dialog = Gtk.Dialog(
            title=title,
            parent=parent_window,
            modal=True,
            destroy_with_parent=True,
        )

        dialog.add_button(_("_Cancel"), Gtk.ResponseType.CANCEL)
        dialog.add_button(_("_OK"), Gtk.ResponseType.OK)

        content_area = dialog.get_content_area()
        content_area.set_spacing(12)
        content_area.set_margin_start(12)
        content_area.set_margin_end(12)
        content_area.set_margin_top(12)
        content_area.set_margin_bottom(12)

        # Add message label
        if message:
            label = Gtk.Label(label=message)
            label.set_halign(Gtk.Align.START)
            content_area.pack_start(label, False, False, 0)

        # Add text entry
        entry = Gtk.Entry()
        entry.set_text(default_value)
        entry.set_hexpand(True)
        entry.set_activates_default(True)
        content_area.pack_start(entry, False, False, 0)

        # Set default button
        ok_button = dialog.get_widget_for_response(Gtk.ResponseType.OK)
        if ok_button:
            ok_button.set_can_default(True)
            dialog.set_default_response(Gtk.ResponseType.OK)

        content_area.show_all()

        # Focus on entry
        entry.grab_focus()

        response = dialog.run()
        result = None

        if response == Gtk.ResponseType.OK:
            result = entry.get_text()

        dialog.destroy()
        return result

    @staticmethod
    def show_error_dialog(title, message, parent_window=None):
        """
        Show an error dialog to the user.

        Args:
            title: Dialog window title
            message: Error message to display
            parent_window: Optional parent Gtk window
        """
        dialog = Gtk.MessageDialog(
            parent=parent_window,
            modal=True,
            message_type=Gtk.MessageType.ERROR,
            buttons=Gtk.ButtonsType.OK,
            text=title,
        )
        dialog.format_secondary_text(message)
        dialog.run()
        dialog.destroy()

    @staticmethod
    def show_info_dialog(title, message, parent_window=None):
        """
        Show an info dialog to the user.

        Args:
            title: Dialog window title
            message: Info message to display
            parent_window: Optional parent Gtk window
        """
        dialog = Gtk.MessageDialog(
            parent=parent_window,
            modal=True,
            message_type=Gtk.MessageType.INFO,
            buttons=Gtk.ButtonsType.OK,
            text=title,
        )
        dialog.format_secondary_text(message)
        dialog.run()
        dialog.destroy()
