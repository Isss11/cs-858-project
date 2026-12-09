import torch

def image_pgd(loss_fn, x: torch.Tensor, eps: float,
              alpha: float, steps: int, target = None, only_top_grads: float = 1.0, random_start: bool = True,
              log_every: int = 100) -> torch.Tensor:
    """ Standard PGD algorithm on images where the expected inputs are [0,1].
    If your image does not follow the [0,1] ranges, please resize before calling
    this function.

    The loss function needs to be implemented yourself, and it only
    takes the adversarial image x, the target and the original input,
    so design your functions accordingly.
    """

    # Random start inside the L-infinity epsilon ball, keeping pixels in [0, 1].
    perturbation = (torch.rand_like(x) * 2 - 1) * eps if random_start else torch.zeros_like(x)
    perturbation = torch.clip(x + perturbation, 0, 1) - x

    # Perform the attack: iterate through the number of steps and perform the attack
    for step in range(1, steps + 1):
        perturbation = perturbation.requires_grad_()
        loss = loss_fn(x + perturbation, target, x)
        # Log the first step, every log_every steps, and the last step.
        if step == 1 or step == steps or (log_every and step % log_every == 0):
            value = loss.item() if isinstance(loss, torch.Tensor) else loss
            print(f"Step {step}/{steps} objective: {value} alpha: {alpha}")

        with torch.no_grad():
            grad = perturbation.grad.data

            assert only_top_grads >= 0 and only_top_grads <= 1
            if only_top_grads < 1.0:
                # Calculate the gradient magnitude
                grad_magnitude = torch.abs(grad)
                # Determine the threshold for the top N% of gradients
                k = int(
                    only_top_grads * grad_magnitude.numel()
                )  # N% of the total number of elements
                threshold = torch.kthvalue(
                    grad_magnitude.view(-1), k=grad_magnitude.numel() - k + 1
                ).values
                # Create a mask for the top 20% gradients
                mask = grad_magnitude >= threshold
                # Calculate update direction based on the mask
                grad = mask.to(grad.dtype) * grad

            grad_sign = grad.sign()
            perturbation = perturbation + alpha * grad_sign

            # Project the perturbation back into the epsilon ball, then ensure
            # the resulting image remains in the valid pixel range [0, 1].
            perturbation = torch.clamp(perturbation, min=-eps, max=eps)
            perturbation = torch.clamp(x + perturbation, min=0, max=1) - x
        perturbation = perturbation.detach()

        # Halve the step size every 100 iterations (floor 0.001): test the loop counter,
        # not the total step count, or it halves after every update.
        if step % 100 == 0:
            alpha = max(alpha / 2, 0.001)
    return x + perturbation
