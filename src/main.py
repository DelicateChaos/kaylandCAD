from run import *
from models import GAT, GCN, GIN, PNA, GraphSAGE, graphGPS
from data import *
from utils import save_pred_gif

if __name__ == "__main__":

    data_cfg = Delaunay.Config(
        n_samples=1000,
        val_frac=0.2,
        n_points=100,
        batch_size=64,
        msg_type="knn",
        k=8,
    )
    data_class = Delaunay

    train_cfg = TrainConfig(lr=3e-4, epochs=3000, weight_decay=1e-3)

    cfg = RunConfig(
        seed=0,
        data_cfg=data_cfg,
        model_cfg=GCN.Config(
            in_dim=2,
            hid=128,
            out_dim=64,
            dropout=0.01,
            layers=4,
            edge_mlp=True,
        ),
        train=train_cfg,
        tags={"note": ""},
        data_class=data_class,
        model_class=GCN.model,
    )
    # print(run(cfg))

    cfg = RunConfig(
        seed=0,
        data_cfg=data_cfg,
        model_cfg=GraphSAGE.Config(
            in_dim=2,
            hid=128,
            out_dim=64,
            dropout=0.01,
            layers=4,
            edge_mlp=True,
            project=True,
            aggr="mean",
        ),
        train=train_cfg,
        tags={"note": ""},
        data_class=data_class,
        model_class=GraphSAGE.model,
    )
    # print(run(cfg))

    cfg = RunConfig(
        seed=0,
        data_cfg=data_cfg,
        model_cfg=GIN.Config(
            in_dim=2,
            hid=128,
            out_dim=64,
            dropout=0.01,
            layers=4,
            edge_mlp=True,
            train_eps=True,
        ),
        train=train_cfg,
        tags={"note": ""},
        data_class=data_class,
        model_class=GIN.model,
    )
    # print(run(cfg))

    cfg = RunConfig(
        seed=0,
        data_cfg=data_cfg,
        model_cfg=GAT.Config(
            in_dim=2,
            hid=128,
            out_dim=64,
            dropout=0.01,
            layers=2,
            heads=4,
            concat=True,
            edge_mlp=True,
        ),
        train=train_cfg,
        tags={"note": ""},
        data_class=data_class,
        model_class=GAT.model,
    )
    # print(run(cfg))

    data_load = data_class.loader(data_cfg)
    print(data_load)
    pna_deg = PNA.model.get_degree_histogram(data_load)
    cfg = RunConfig(
        seed=0,
        data_cfg=data_cfg,
        model_cfg=PNA.Config(
            in_dim=2,
            hid=128,
            out_dim=64,
            dropout=0.01,
            layers=3,
            deg=pna_deg,
            aggregators=("mean", "min", "max", "std"),
            scalers=("identity", "amplification", "attenuation"),
            towers=8,
            pre_layers=3,
            post_layers=3,
            train_norm=True,
            divide_input=False,
            edge_mlp=True,
        ),
        train=train_cfg,
        tags={"note": ""},
        data_class=data_class,
        model_class=PNA.model,
    )
    # print(run(cfg))
    cfg = RunConfig(
        seed=0,
        data_cfg=data_cfg,
        model_cfg=graphGPS.Config(
            in_dim=2,
            hid=128,
            out_dim=64,
            dropout=0.01,
            layers=4,
            heads=8,
            attn_dropout=0.0,
            edge_mlp=True,
            attn_type="multihead",
            redraw_interval=None,
        ),
        train=train_cfg,
        tags={"note": ""},
        data_class=data_class,
        model_class=graphGPS.model,
    )
    print(run(cfg))
