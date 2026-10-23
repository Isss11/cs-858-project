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

    # Random start inside the L-infinity epsilon ball, keeping pixels in [0, 1].
    perturbation = (torch.rand_like(x) * 2 - 1) * eps # Creates pertubation values within the range [-eps, eps]
    perturbation = torch.clip(x + perturbation, 0, 1) - x

    # Perform the attack: iterate through the number of steps and perform the attack
    for step in range(1, steps + 1):
        print(f"Step {step}/{steps}")
        perturbation = perturbation.requires_grad_()
        loss = loss_fn(x + perturbation, target, x)
        with torch.no_grad():
            grad = perturbation.grad.data
            grad_sign = grad.sign()
            perturbation = perturbation + alpha * grad_sign

            # Project the perturbation back into the epsilon ball, then ensure
            # the resulting image remains in the valid pixel range [0, 1].
            perturbation = torch.clamp(perturbation, min=-eps, max=eps)
            perturbation = torch.clamp(x + perturbation, min=0, max=1) - x
        perturbation = perturbation.detach()

        if steps % 100 == 0:
            alpha = max(alpha / 2, 0.001)

    return x + perturbation
