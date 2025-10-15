lines = open('matrix.csv').readlines()

tasks = [name.replace("_", " ").strip() for name in lines[0].split(",")[1:]]
results = {task: {} for task in tasks}
models = []

for line in lines[1:]:
    cells = line.split(",")
    model = cells[0].replace("_", " ").strip()
    models.append(model)
    for i in range(1, len(cells)):
        results[tasks[i - 1]][model] = float(cells[i])

task_min = {task: min(list(results[task].values())) for task in tasks}
task_max = {task: max(list(results[task].values())) for task in tasks}

results_normalized = {
    task: {model: (results[task][model] - task_min[task]) / (task_max[task] - task_min[task]) for model in models} for
    task in tasks}

with open('Model_Task_NAS_Comparison.tex', 'wt') as fout:
    fout.write("\\begin{tabular}{|" + "|".join(["c"] * (len(tasks) + 1)) + "|}\n\\hline\n")
    fout.write(" & \\bf" + " & \\bf".join(tasks) + " \\\\\n\\hline\n")
    for model in models:
        fout.write("\\bf ")
        fout.write(model)
        for task in tasks:
            value = results_normalized[task][model]
            if value > 0.5:
                color = "red!" + str(int((2 * value - 1) * 30))
            else:
                color = "yellow!" + str(int((1 - 2 * value) * 30))
            font = "\\bf " if task == model else ""
            fout.write(" & \cellcolor{" + color + "} {" + font + f"{results[task][model]:.2f}}}")
        fout.write(" \\\\\n\\hline\n")
    fout.write("\\end{tabular}\n")