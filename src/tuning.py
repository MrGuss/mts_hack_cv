import optuna

from .preprocessing import key_for


def tune(experiment, data, trials, epochs, seed, run):
    study = optuna.create_study(
        study_name=key_for([experiment, str(data), epochs, seed]), direction="maximize", load_if_exists=True,
        storage=optuna.storages.JournalStorage(
            optuna.storages.journal.JournalFileBackend("artifacts/experiments/optuna.log")),
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=1, n_warmup_steps=3),
    )

    def objective(trial):
        params = dict(lr0=trial.suggest_float("lr0", .0001, .003, log=True),
                      lrf=trial.suggest_float("lrf", .01, .2, log=True),
                      weight_decay=trial.suggest_float("weight_decay", .00001, .001, log=True),
                      optimizer=trial.suggest_categorical("optimizer", ["AdamW", "SGD"]),
                      warmup_epochs=trial.suggest_int("warmup_epochs", 1, 3))

        def report(trainer):
            score = trainer.metrics.get("metrics/mAP50-95(B)")
            if score is not None:
                trial.report(float(score), trainer.epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()

        summary = run(f"E{7+trial.number:02d}", experiment, data, epochs, params, report)
        trial.set_user_attr("recall", summary["recall"])
        return summary["ap5095"]

    remaining = max(0, trials-len([t for t in study.trials if t.state.is_finished()]))
    if remaining:
        study.optimize(objective, n_trials=remaining)
    study.trials_dataframe().to_csv("artifacts/metrics/optuna_trials.csv", index=False)
    complete = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
    best = max(complete, key=lambda trial: (trial.value, trial.user_attrs.get("recall", 0))).params if complete else {}
    return best, study.trials
