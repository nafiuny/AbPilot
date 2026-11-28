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

from data.dataset import create_dataloader 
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
    parser = argparse.ArgumentParser(description='Arguments for AbPilot')
    parser.add_argument("--run", type=str, default='generate', choices=['train', 'test', 'generate'], help="Run mode: train, test, or generate")
    parser.add_argument("--loging_level", choices=["debug", "info"], default="info", help="logging level")
    parser.add_argument("--single_input", type=str, default='EVQLVESGGGLIQPGGSLRLSCAASGFIVSRNYMIWVRQAPGKGLEWVSVIYSGGSTFYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYC************WGQGTLVTVSS',help="Heavy chain sequence with * for CDR positions")
    parser.add_argument("--single_input_light", type=str, default='EIVLTQSPGTLSLSPGERATLSCRASQSISSSYLAWYQQKPGQAPRLLIYGATSRATGTPDRFSGSGSGTDFTLTINRLEPEDFAVYYCQQYGSSPGYTFGQGTKLEIKR', help="Light chain sequence")
    parser.add_argument("--antigen_seq", type=str, default='NLCPFGEVFNATRFASVYAWNRKRISNCVADYSVLYNSASFSTFKCYGVSPTKLNDLCFTNVYADSFVIRGDEVRQIAPGQTGKIADYNYKLPDDFTGCVIAWNSNNLDSKVGGNYNYRYRLFRKSNLKPFERDISTEIYQAGSKPCNGVEGFNCYFPLQSYGFQPTNGVGYQPYRVVVLSFELLHAPATVCGPKK', help="Antigen sequence")
    
    # ============================================================
    # Model paths
    # ============================================================
    parser.add_argument("--antibody_model_name", type=str, default='C:/AbPilot/models/IgBert', help="Path to IgBERT model")
    parser.add_argument("--antigen_model_name", type=str, default='C:/AbPilot/models/esm2_t6_8M_UR50D', help="Path to ESM2 model")
    parser.add_argument('--checkpoint', type=str, default='output/model/checkpoints/last.ckpt', help="Path to checkpoint file")
    parser.add_argument('--root_dir', type=str, default='output', help="Root directory for outputs")
    parser.add_argument('--exp_dir', type=str, default='model', help="Experiment directory name")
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
