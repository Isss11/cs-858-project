import torch

def image_pgd(loss_fn, x: torch.Tensor, eps: float,
              alpha: float, steps: int, target = None):
    """ Standard PGD algorithm on images where the expected inputs are [0,1].
    If your image does not follow the [0,1] ranges, please resize before calling
    this function.

    The loss function needs to be implemented yourself, and it only
    takes the adversarial image x, the target and the original input,
    so design your functions accordingly    
    """

    # Random start: enstrict pixels to [0,1]
    perturbation = (torch.rand_like(x) * 2 - 1) * eps
    perturbation = torch.clip(x + perturbation, 0, 1) - x

    # Perform the attack: iterate through the number of steps and perform the attack
    for _ in range(steps):
        perturbation = perturbation.requires_grad_()
        loss_fn(x + perturbation, target, x)
        with torch.no_grad():
            grad = perturbation.grad.data
            grad_sign = grad.sign()
            perturbation = torch.clip(perturbation + alpha * grad_sign, 0, 1)
        perturbation = (torch.clip(x + perturbation, 0, 1) - x).detach()


            
        # grad = torch.autograd.grad(loss, perturbation)
        # perturbation = perturbation + alpha * grad.sign()
        # perturbation = perturbation.clamp(-eps, eps)
        # perturbation = ((x + perturbation).clamp(0, 1) - x).detach()

    return x + perturbation
