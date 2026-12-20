# Job Version Labels

The Launch form accepts an optional **Version name (KaggleFleet label)** of up to
50 characters. KaggleFleet stores this value with the Job and displays it in the
Jobs list and job-linked notifications.

Example:

```text
Kaggle version: 7
KaggleFleet version label: CIFAR100_seed44_baseline
```

## Important distinction

The Version Label is **KaggleFleet-local metadata**. It is not the official
Kaggle.com Version Name field and is not sent to Kaggle. The current
`kaggle kernels push` flow and the documented `save_kernel` request do not expose
a supported Version Name input. To set the official Kaggle Version Name, use
Kaggle.com after submission.

The numeric Kaggle version is tracked separately. KaggleFleet displays it only
when it has a source of confirmation (the successful push acknowledgement or
an operator-attested version during reconciliation). It never guesses a version
number from the latest version on the kernel.

Changing the Version Label does not change the notebook's code, parameters,
random seed, Kernel title, or Kernel slug. Use the Parameters field or notebook
code to set values such as `seed=44`. Use the Kernel title to name the Kaggle
notebook itself.

## Notifications

Telegram and the generic webhook channel (including Discord webhook endpoints)
include the confirmed Kaggle version and Version Label on Job-linked lifecycle
messages, such as PUSHED, RUNNING, COMPLETE and ERROR. If the Kaggle version
has not been confirmed, the notification says so rather than displaying an
assumed number.

Webhook JSON includes the same `kaggle_version`, `version_label` and
`version_source` context alongside the event payload.
