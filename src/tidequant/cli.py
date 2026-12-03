import typer

app = typer.Typer(no_args_is_help=True)


@app.command()
def doctor() -> None:
    """检查运行环境与数据可用性。"""
    typer.echo("doctor: not implemented yet")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
