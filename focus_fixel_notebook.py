# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.13.0",
#     "anywidget>=0.9.13",
#     "traitlets>=5.14.0",
# ]
# ///

import marimo

__generated_with = "0.20.4"
app = marimo.App(width="full", app_title="Focus on Fixel")


@app.cell
def _():
    import marimo as mo
    from focus_fixel_app.widget import FocusFixelWidget

    dbs_widget = mo.ui.anywidget(FocusFixelWidget())
    dbs_widget
    return


if __name__ == "__main__":
    app.run()
