# Slurm scripts

The scripts here do not set a Slurm account. Slurm takes it from the
environment instead, so the same scripts work for anyone with access to the
cluster and no account name sits in the repository.

Set it once in `.env` (copy the lines from `.env.example`):

```bash
export SLURM_ACCOUNT=your_account
export SBATCH_ACCOUNT="$SLURM_ACCOUNT"
export SALLOC_ACCOUNT="$SLURM_ACCOUNT"
```

Then `source .env` before submitting. `sbatch` reads `SBATCH_ACCOUNT`, `srun`
reads `SLURM_ACCOUNT` and `salloc` reads `SALLOC_ACCOUNT`. An environment
variable overrides an `#SBATCH` line in a script, and a command-line
`--account` overrides both.

If these variables are unset, Slurm falls back to your default account
(`sacctmgr show user $USER` shows `DefaultAccount`). If that is not the project
account, set the variables. With no variable and no default account, `sbatch`
refuses the job at submission with an invalid account error.

Many scripts still hardcode paths under the project directory. Moving those to
a variable is tracked separately.
