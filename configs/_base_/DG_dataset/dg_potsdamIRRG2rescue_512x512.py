_base_ = [
    "./potsdamIRRG_rescue_512x512.py",
    "./rescue_512x512.py",

]
train_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    pin_memory=True,
    sampler=dict(type="InfiniteSampler", shuffle=True),
    dataset={{_base_.train_PotsdamIRRG_Rescue}},
)
val_dataloader = dict(
    batch_size=12,
    num_workers=12,
    persistent_workers=True,
    sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=dict(
        type="ConcatDataset",
        datasets=[
            {{_base_.val_Rescue}},


        ],
    ),
)
test_dataloader = val_dataloader

val_evaluator = dict(
    type="DGIoUMetric",
    iou_metrics=["mIoU"],
    dataset_keys=["rescuenet/"],
    mean_used_keys=["rescuenet/"],
)

test_evaluator = val_evaluator