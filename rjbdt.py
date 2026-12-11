import typer

from fetch.fetch import app as fetch_app
from pages.pages import pages
from results.results import results
from train.train import train

app = typer.Typer()
app.add_typer(fetch_app, name="fetch")
app.command()(train)
app.command(name="test")(results)
app.command()(pages)

if __name__ == "__main__":
    app()
