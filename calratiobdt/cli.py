import typer

from calratiobdt.fetch.fetch import app as fetch_app
from calratiobdt.pages.pages import pages
from calratiobdt.results.results import results
from calratiobdt.train.train import train

app = typer.Typer()
app.add_typer(fetch_app, name="fetch")
app.command()(train)
app.command(name="test")(results)
app.command()(pages)

if __name__ == "__main__":
    app()
