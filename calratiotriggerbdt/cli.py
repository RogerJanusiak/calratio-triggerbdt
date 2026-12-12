import typer

from calratiotriggerbdt.fetch.fetch import app as fetch_app
from calratiotriggerbdt.pages.pages import pages
from calratiotriggerbdt.test.test import test
from calratiotriggerbdt.train.train import train

app = typer.Typer()
app.add_typer(fetch_app, name="fetch")
app.command()(train)
app.command()(test)
app.command()(pages)

if __name__ == "__main__":
    app()
