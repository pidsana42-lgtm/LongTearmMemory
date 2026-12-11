import kaggle_benchmarks as kbench

@kbench.task(name="say-hi", description="Connectivity check: greet the model.")
def say_hi(llm) -> None:
    r = llm.prompt("hi")
    print("MODEL REPLY:", r)

say_hi.run(kbench.llm)
