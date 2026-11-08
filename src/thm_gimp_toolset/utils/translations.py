"""
Translation layer: ``_()`` and the active gettext catalog.

Stdlib-only, so both the GIMP side and the worker subprocess import it. The
worker inherits GIMP's environment, so both pick the same language.
"""

import gettext
import locale
import os
import sys
from pathlib import Path
from typing import List, Optional

from .logging_setup import get_logger

logger = get_logger("translations")

DOMAIN = "base"


def _project_root() -> Path:
    # src/thm_gimp_toolset/utils/translations.py -> project root
    return Path(__file__).resolve().parents[3]


def _windows_ui_language() -> Optional[str]:
    """The Windows display language as a gettext code (e.g. ``de_DE``), if known."""
    try:
        import ctypes

        lang_id = ctypes.windll.kernel32.GetUserDefaultUILanguage()
        return locale.windows_locale.get(lang_id)
    except Exception:
        return None


def get_default_user_language() -> Optional[str]:
    """The OS user language; used when none of the gettext environment variables is set."""
    if sys.platform == "win32":
        language = _windows_ui_language()
        if language:
            return language
    try:
        language = locale.getlocale(locale.LC_MESSAGES if hasattr(locale, "LC_MESSAGES") else locale.LC_CTYPE)[0]
    except (ValueError, TypeError):
        language = None
    return language or None


def _requested_languages() -> List[str]:
    """Languages in gettext's priority order: LANGUAGE, LC_ALL, LC_MESSAGES, LANG, then the OS."""
    for envar in ("LANGUAGE", "LC_ALL", "LC_MESSAGES", "LANG"):
        value = os.environ.get(envar)
        if value:
            return [lang for lang in value.split(":") if lang]
    default = get_default_user_language()
    return [default] if default else []


_LANGUAGES = _requested_languages()


class I18N:
    localedir = str(_project_root() / "locale")
    locale = _LANGUAGES[0] if _LANGUAGES else "en"
    # fallback=True: with no catalog for the language, _() returns its argument
    translate = gettext.translation(DOMAIN, localedir, languages=_LANGUAGES or None, fallback=True)

    @staticmethod
    def install_locale(locale, verbose=True):
        I18N.locale = locale
        I18N.translate = gettext.translation(DOMAIN, I18N.localedir, languages=[locale], fallback=True)
        I18N.translate.install()
        if verbose:
            logger.info(_("Switched locale to: {0}").format(locale))

    @staticmethod
    def gettext(s):
        try:
            return I18N.translate.gettext(s)
        except KeyError:
            return s


'''
NOTE when gathering the translation strings, run from the project root:

    ```python C:\\Python310\\Tools\\i18n\\pygettext.py -d base -o locale\\base.pot src scripts```

The POT output file can be used as source for the PO files in each locale,
which go in locale\\<lang>\\LC_MESSAGES\\base.po.
Run personal script C:\\Scripts\\i18n_manager.py to generate new PO files and look for invalid translations.

Then for each locale once the PO files are set up as desired, run below in the deepest locale directory to produce the MO file from the PO file:
    ```python C:\\Python310\\Tools\\i18n\\msgfmt.py -o base.mo base```
'''

_ = I18N.gettext
