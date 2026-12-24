import torch
from models import SCPaT


class Exp_Basic:
    def __init__(self, args):
        self.args = args
        self.model_dict = {'SCPaT': SCPaT}
        self.device = torch.device(f'cuda:{args.gpu}' if args.use_gpu else 'cpu')
        self.model = self._build_model().to(self.device)

    def _build_model(self):
        raise NotImplementedError
