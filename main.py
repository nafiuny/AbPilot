#main.py
import logging
import warnings
import os
import argparse
import torch
import pytorch_lightning as pl

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message="The `device` argument is deprecated")
logging.basicConfig(level=logging.WARNING)

from data.dataset_v24_edited import create_dataloader 
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import ModelCheckpoint, TQDMProgressBar
from transformers import BertTokenizer, AutoModel
from model import AbPilot

  

logger = logging.getLogger(__name__)
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
    level=logging.INFO
)
log = logger


def main(args):
    
    pl.seed_everything(42)
    dataloaders = create_dataloader(
        dataset_name=args.dataset,
        ab_tokenizer_name=args.antibody_model_name,
        ag_tokenizer_name=args.antigen_model_name,
        cache=args.cache,
        bsize=args.bsize,
        bsize_eval=args.bsize_eval,
        num_workers=args.num_data_workers
    )

    tb_dir = os.path.join(args.root_dir, args.exp_dir, "tb_logs")
    tb_logger = TensorBoardLogger(tb_dir, version=0)

    checkpoint_dir = os.path.join(args.root_dir, args.exp_dir, 'checkpoints')
    os.makedirs(checkpoint_dir, exist_ok=True)

    if os.path.exists(args.checkpoint):
        restart_model = args.checkpoint
    else:
        if args.resume:
            file = os.path.join(checkpoint_dir, 'last.ckpt')
            if os.path.exists(file):
                restart_model = file
            else:
                log.info(f'The model {file} does not exist')
                restart_model = None
        else:
            restart_model = None
            
    if args.run == 'train':
        model = HBindAbLight(
            antibody_model_name=args.antibody_model_name,
            antigen_model_name=args.antigen_model_name,
            cache=args.cache,
            lr=args.lr,
            num_samples=args.num_samples
        )
        
        checkpoint_callback = ModelCheckpoint(
            dirpath=checkpoint_dir,
            save_last=True,
            every_n_epochs=1
        )
        trainer = pl.Trainer(
            max_epochs=args.max_epochs,
            accelerator='gpu',
            devices=1,
            default_root_dir=os.path.join(args.root_dir, args.exp_dir),
            logger=tb_logger,
            callbacks=[checkpoint_callback, TQDMProgressBar()],
        )
        trainer.fit(
            model=model,
            train_dataloaders=dataloaders['train'],
            val_dataloaders=dataloaders['validation'],
            ckpt_path=restart_model
        )

    elif args.run == 'test':
        if restart_model is None:
            log.info(f'The model checkpoint was not found, cannot do testing')
            return

        model = HBindAbLight.load_from_checkpoint(
            restart_model,
            strict=False
        )
        
        trainer = pl.Trainer(
            accelerator='gpu',
            devices=1,
            default_root_dir=os.path.join(args.root_dir, args.exp_dir),
            logger=tb_logger
        )

        trainer.test(model, dataloaders=dataloaders['test'])
        
    elif args.run == 'generate':
        if restart_model is None:
            log.info(f'The model checkpoint was not found, cannot do inference')
            return

        model = HBindAbLight.load_from_checkpoint(restart_model, strict=False)
        model.eval()
        model = model.to("cuda")
        
        antibody_seq = args.single_input
        light_seq = args.single_input_light
        antigen_seq = args.antigen_seq
                
        fasta_path = os.path.join(args.root_dir, args.exp_dir, "generate.fasta")
        os.makedirs(os.path.dirname(fasta_path), exist_ok=True)

        model.generate_fasta(
            heavy_seq=antibody_seq,
            light_seq=light_seq,
            antigen_seq=antigen_seq,
            fasta_path=fasta_path,
            num_samples=args.num_samples
        )
        print("FASTA saved to", fasta_path)
    
    else:
        raise ValueError("Invalid run mode. Allowed modes are 'train', 'test', and 'generate'.")


if __name__ == "__main__":

    # ============================================================
    # Parsing arguments
    # ============================================================
    parser = argparse.ArgumentParser(description='Arguments for HBindAbLight V24')
    parser.add_argument("--run", type=str, default='generate', choices=['train', 'test', 'generate'], help="Run mode: train, test, or generate")
    parser.add_argument("--loging_level", choices=["debug", "info"], default="info", help="logging level")
    parser.add_argument("--single_input", type=str, default='EVQLVESGGGLIQPGGSLRLSCAASGFIVSRNYMIWVRQAPGKGLEWVSVIYSGGSTFYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYC************WGQGTLVTVSS',help="Heavy chain sequence with * for CDR positions")
    parser.add_argument("--single_input_light", type=str, default='EIVLTQSPGTLSLSPGERATLSCRASQSISSSYLAWYQQKPGQAPRLLIYGATSRATGTPDRFSGSGSGTDFTLTINRLEPEDFAVYYCQQYGSSPGYTFGQGTKLEIKR', help="Light chain sequence")
    parser.add_argument("--antigen_seq", type=str, default='NLCPFGEVFNATRFASVYAWNRKRISNCVADYSVLYNSASFSTFKCYGVSPTKLNDLCFTNVYADSFVIRGDEVRQIAPGQTGKIADYNYKLPDDFTGCVIAWNSNNLDSKVGGNYNYRYRLFRKSNLKPFERDISTEIYQAGSKPCNGVEGFNCYFPLQSYGFQPTNGVGYQPYRVVVLSFELLHAPATVCGPKK', help="Antigen sequence")
    
    # ============================================================
    # Model paths
    # ============================================================
    parser.add_argument("--antibody_model_name", type=str, default='C:/Afiuny/RDBERT/final/models/IgBert', help="Path to IgBERT model")
    parser.add_argument("--antigen_model_name", type=str, default='C:/Afiuny/RDBERT/final/models/esm2_t6_8M_UR50D', help="Path to ESM2 model")
    parser.add_argument('--checkpoint', type=str, default='output/model_v24_edited_no_contrastive/checkpoints/last.ckpt', help="Path to checkpoint file")
    parser.add_argument('--root_dir', type=str, default='output', help="Root directory for outputs")
    parser.add_argument('--exp_dir', type=str, default='model_v24_edited_no_contrastive', help="Experiment directory name")
    parser.add_argument('--dataset', type=str, default='sabdab', help="Dataset name")
    
    # ============================================================
    # Training parameters
    # ============================================================
    parser.add_argument('--bsize', type=int, default=32, help="Batch size for training")
    parser.add_argument('--bsize_eval', type=int, default=32, help="Batch size for evaluation")
    parser.add_argument('--lr', default=3e-5, type=float, help="Learning rate")
    parser.add_argument('--num_samples', type=int, default=100, help="Number of samples for testing/generation")
    parser.add_argument('--max_epochs', type=int, default=70, help="Maximum number of training epochs")
    parser.add_argument('--resume', action="store_true", help="Resume training from last checkpoint")
    parser.add_argument('--cache', type=str, default='cache', help="Cache directory for models")
    parser.add_argument('--num_data_workers', type=int, default=0, help="Number of data loading workers")
    
    # ============================================================
    # Optional advanced parameters
    # ============================================================
    #parser.add_argument('--bar', default=10, type=int, help="Progress bar refresh rate")

    args = parser.parse_args()

    main(args)

"""
7bz5 (train) 100
cdrh3: AREAYGMDV
heavy: EVQLVESGGGLVQPGGSLRLSCAASGFIVSSNYMSWVRQAPGKGLEWVSVIYSGGSTYYADSVKGRFTISRHNSKNTLYLQMNSLRAEDTAVYYCAREAYGMDVWGQGTTVTVSS
heavy_mask: EVQLVESGGGLVQPGGSLRLSCAASGFIVSSNYMSWVRQAPGKGLEWVSVIYSGGSTYYADSVKGRFTISRHNSKNTLYLQMNSLRAEDTAVYYC*********WGQGTTVTVSS
light: DIVMTQSPSFLSASVGDRVTITCRASQGISSYLAWYQQKPGKAPKLLIYAASTLQSGVPSRFSGSGSGTEFTLTISSLQPEDFATYYCQQLNSYPPYTFGQGTKLEIKR
antigen: NLCPFGEVFNATRFASVYAWNRKRISNCVADYSVLYNSASFSTFKCYGVSPTKLNDLCFTNVYADSFVIRGDEVRQIAPGQTGKIADYNYKLPDDFTGCVIAWNSNNLDSKVGGNYNYLYRLFRKSNLKPFERDISTEIYQAGSTPCNGVEGFNCYFPLQSYGFQPTNGVGYQPYRVVVLSFELLAPATVCGPK

7urq (val) 100
cdrh3: ARDLEVAGAIDY
heavy: EVQLVESGGGLIQPGGSLRLSCAASGFIVSRNYMIWVRQAPGKGLEWVSVIYSGGSTFYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCARDLEVAGAIDYWGQGTLVTVSS
heavy_mask: EVQLVESGGGLIQPGGSLRLSCAASGFIVSRNYMIWVRQAPGKGLEWVSVIYSGGSTFYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYC************WGQGTLVTVSS
light: EIVLTQSPGTLSLSPGERATLSCRASQSISSSYLAWYQQKPGQAPRLLIYGATSRATGTPDRFSGSGSGTDFTLTINRLEPEDFAVYYCQQYGSSPGYTFGQGTKLEIKR
antigen: NLCPFGEVFNATRFASVYAWNRKRISNCVADYSVLYNSASFSTFKCYGVSPTKLNDLCFTNVYADSFVIRGDEVRQIAPGQTGKIADYNYKLPDDFTGCVIAWNSNNLDSKVGGNYNYRYRLFRKSNLKPFERDISTEIYQAGSKPCNGVEGFNCYFPLQSYGFQPTNGVGYQPYRVVVLSFELLHAPATVCGPKK



cd C:\Afiuny\RDBERT\final
conda activate afiuny_env
python main_v24_edited.py

8JYR
cdr h3 
ARMNYGSGYAMDY
masket heavy
EIQLQQSGPELVKPGASVKVSCKASGYAFTSYNMYWVKQSHGKSLEWIGYIDPKHGGTSYNQKFKGKATMTVDKSSNTANMHLNSLTSEDSAVYYC*************WGQGTSVTVSS
light
NIVLTQSPASLAVSLGQRATISCRASESVDSYGNSFMHWYQQKPGQPPKLLIFLASNLESGVPPRFSGSGSRTDFTLTIDPVEADDAATYYCQQNNEDLRTFGGGTKLEIK
antygen
TQVCTGTDMKLRLPASPETHLDMLRHLYQGCQVVQGNLELTYLPTNASLSFLQDIQEVQGYVLIAHNQVRQVPLQRLRIVRGTQLFEDNYALAVLDNGDPLNNTTPVTGASPGGLRELQLRSLTEILKGGVLIQRNPQLCYQDTILWKDIFHKNNQLALTLIDTNRSRACHPCSPMCKGSRCWGESSEDCQSLT



5JXE
cdrh3
ARRDYRFDMGFDY
heavy masked
QVQLVQSGVEVKKPGASVKVSCKASGYTFTNYYMYWVRQAPGQGLEWMGGINPSNGGTNFNEKFKNRVTLTTDSSTTTAYMELKSLQFDDTAVYYC*************WGQGTTVTVSS
light
EIVLTQSPATLSLSPGERATLSCRASKGVSTSGYSYLHWYQQKPGQAPRLLIYLASYLESGVPARFSGSGSGTDFTLTISSLEPEDFAVYYCQHSRDLPLTFGGGTKVEIK
antigen
NPPTFSPALLVVTEGDNATFTCSFSNTSESFVLNWYRMSPSNQTDKLAAFPEDRSQPGQDSRFRVTQLPNGRDFHMSVVRARRNDSGTYLCGAISLAPKAQIKESLRAELRVTE



Epoch 5:  68%|▋| 112/165 [04:24<02:05,  2.36s/it, loss=0.811, v_num=0, valid_AAR_epoch=0.694, valid_epitope_acc=0.696, train_loss=0.890, loss_diff=0.439, loss_residue_cl=1.850, loss_protein_cl=1.590, loss_calibration=0.00458, loss_epi=0
Epoch 35:  76%|██▎| 125/165 [04:40<01:29,  2.24s/it, loss=0.434, v_num=0, valid_AAR_epoch=0.738, valid_epitopَ=0.933, train_loss=0.444, loss_diff=0.272, loss_residue_cl=0.308, loss_protein_cl=0.174, loss_calibr=0.0214, loss_epi=0.0836]
Epoch 55:  13%|▌   | 21/165 [00:43<05:00,  2.08s/it, loss=0.355, v_num=0, valid_AAR_epoch=0.758, valid_epitopَ=0.933, train_loss=0.362, loss_diff=0.223, loss_residue_cl=0.232, loss_protein_cl=0.145, loss_calibr=0.0218, loss_epi=0.0814]
Epoch 69:  74%|██▏| 122/165 [04:31<01:35,  2.22s/it, loss=0.353, v_num=0, valid_AAR_epoch=0.759, valid_epitopَ=0.933, train_loss=0.343, loss_diff=0.211, loss_residue_cl=0.213, loss_protein_cl=0.140, loss_calibr=0.0212, loss_epi=0.0808]
Epoch 69: 100%|███| 165/165 [06:29<00:00,  2.36s/it, loss=0.346, v_num=0, valid_AAR_epoch=0.756, valid_epitopَ=0.933, train_loss=0.347, loss_diff=0.216, loss_residue_cl=0.216, loss_protein_cl=0.133, loss_calibr=0.0217, loss_epi=0.0808]




model_lightning_v24_edited_no_asea
  | Name               | Type                 | Params
------------------------------------------------------------
0 | ab_encoder         | BertModel            | 418 M
1 | ag_encoder         | EsmModel             | 7.5 M
2 | ag_proj            | Linear               | 328 K
3 | diffusion          | DiffusionDenoiserV24 | 39.9 M
4 | contrastive_losses | ContrastiveLosses    | 0
5 | criterion          | CrossEntropyLoss     | 0
------------------------------------------------------------
40.2 M    Trainable params
426 M     Non-trainable params
466 M     Total params
1,866.563 Total estimated model params size (MB)
Trainer.fit` stopped: `max_epochs=70` reached.
Epoch 69: 100%| 165/165 [04:49<00:00,  1.76s/it, loss=0.313, v_num=0, valid_AAR_epoch=0.759, train_loss=0.316, loss_diff=0.209, loss_residue_cl=0.161, loss_protein_cl=0.190, loss_calibr=0.0134]



model_lightning_v24_edited_no_contrastive
  | Name                      | Type                            | Params
------------------------------------------------------------------------------
0 | ab_encoder                | BertModel                       | 418 M
1 | ag_encoder                | EsmModel                        | 7.5 M
2 | ag_proj                   | Linear                          | 328 K
3 | ab_encoder_with_adapter   | IgBERTWithAdapter               | 424 M
4 | epitope_head              | Linear                          | 1.0 K
5 | bce                       | BCEWithLogitsLoss               | 0
6 | antigen_feature_extractor | AntigenSequenceFeatureExtractor | 11.3 K
7 | diffusion                 | DiffusionDenoiserV24            | 55.7 M
8 | criterion                 | CrossEntropyLoss                | 0
------------------------------------------------------------------------------
61.3 M    Trainable params
426 M     Non-trainable params
487 M     Total params
1,950.654 Total estimated model params size (MB)
"""