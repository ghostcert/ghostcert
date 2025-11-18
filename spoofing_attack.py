import torch
import torch.nn.functional as F
from utils import *


class spoofing_attack:

    def __init__(self, mini_batch=3):
        # pre_defined mini_batch_size
        self.mini_batch = mini_batch

    # =====================================================
    # method 1: multiple mini batches - multiple iterations
    # =====================================================
    def attack_mini_batch_mult_iter(
        self, model, X, y, target, epsilon, lamda, num_iters, batchsize, sigma, mask
    ):

        final_delta = []
        number_mini_batch = batchsize // self.mini_batch
        y = y.repeat(self.mini_batch)

        for _ in range(number_mini_batch):
            delta = torch.zeros_like(X, requires_grad=True)
            X_batch = X.repeat(batchsize, 1, 1, 1)

            # generate gaussian noisy images
            X_batch += torch.randn_like(X_batch).cuda() * sigma

            for t in range(num_iters):
                inputs = X_batch + delta.repeat(batchsize, 1, 1, 1)

                out = model(inputs)
                yp = F.softmax(out, dim=1)
                pred_label = torch.max(yp, 1)[1]

                loss = torch.nn.CrossEntropyLoss()(out, y)  # .sum()
                loss.backward()

                # update noise/perturbation
                with torch.no_grad():
                    delta.data += (
                        lamda * delta.grad.detach() / torch.norm(delta.grad.detach())
                    )
                    delta.data = torch.min(
                        torch.max(delta.detach(), -X), 1 - X
                    )  # clip X+delta to [0,1]

                    # ====== masking step =====
                    if mask is not None:
                        delta.data *= (
                            epsilon
                            / torch.norm(delta.detach()).clamp(min=epsilon)
                            * mask
                        )
                    else:
                        delta.data *= epsilon / torch.norm(delta.detach()).clamp(
                            min=epsilon
                        )

                delta.grad.zero_()

                # display
                if t % 5 == 0 and t > 0:
                    with torch.no_grad():
                        count = torch.bincount(pred_label)
                        class_count = sorted(
                            torch.nonzero(count).reshape(1, -1), reverse=True
                        )
                        topk = torch.topk(model(delta.detach() + X), 7)
                        print(
                            "\nt={:d}, loss={:2.4f}, acc = {:2.4f} ; d= {:2.4f}".format(
                                t,
                                loss.item(),
                                (pred_label == y).sum() / batchsize,
                                torch.norm(delta.data),
                            )
                        )

                # delete to release memory
                del loss

            final_delta.append(delta.detach().clone())
            torch.cuda.empty_cache()

        model.release_mem()
        new_perb = torch.stack(final_delta).squeeze()
        avg_perb = torch.mean(new_perb, dim=0)

        # delete to release memory
        del delta, X_batch, inputs, yp, pred_label, model

        return avg_perb

    # =====================================================
    # method 2: multiple iterations - multiple mini batches (CURRENTLY USED)
    # =====================================================

    def attack_mult_iter_mini_batch(
        self, model, X, y, target, epsilon, lamda, num_iters, batchsize, sigma, mask=None
    ):
        """
        y: a target class if targeted attack (target = True)
        y: a ground-truth/original class if untargeted attack (target = False)
        """

        num_mini_batch = batchsize // self.mini_batch
        delta = torch.zeros_like(X, requires_grad=True)
        X_batch = X.repeat(batchsize, 1, 1, 1)
        y = y.repeat(self.mini_batch)

        # generate gaussian noisy images
        X_batch += torch.randn_like(X_batch).cuda() * sigma
        for t in range(num_iters):
            for j in range(num_mini_batch):
                inputs = X_batch[j : j + self.mini_batch] + delta.repeat(
                    self.mini_batch, 1, 1, 1
                )
                out = model(inputs)
                yp = F.softmax(out, dim=1)
                pred_label = torch.max(yp, 1)[1]

                if target:
                    loss = -torch.nn.CrossEntropyLoss()(out, y)  # y => target label
                else:
                    loss = torch.nn.CrossEntropyLoss()(out, y)  # y => original label

                # loss = torch.nn.CrossEntropyLoss()(out, y)
                loss.backward()

                # update noise/perturbation
                with torch.no_grad():
                    delta.data += (
                        lamda * delta.grad.detach() / torch.norm(delta.grad.detach())
                    )
                    delta.data = torch.min(
                        torch.max(delta.detach(), -X), 1 - X
                    )  # clip X+delta to [0,1]

                    # ====== masking step =====
                    if mask is not None:
                        # # Current masking step 
                        # delta.data *= (
                        #     epsilon
                        #     / torch.norm(delta.detach()).clamp(min=epsilon)
                        #     * mask
                        # )

                        # New masking step
                        delta.data *= (
                            epsilon
                            / torch.norm(delta.detach() * mask).clamp(min=epsilon) * mask
                        )
                    else:
                        delta.data *= epsilon / torch.norm(delta.detach()).clamp(
                            min=epsilon
                        )

                delta.grad.zero_()

                # display
                if t % 5 == 0 and t > 0:
                    with torch.no_grad():
                        count = torch.bincount(pred_label)
                        class_count = sorted(
                            torch.nonzero(count).reshape(1, -1), reverse=True
                        )
                        # top_class = torch.argmax(count)
                        topk = torch.topk(model(delta.detach() + X), 7)
                        print(
                            "\nt={:d}, loss={:2.4f}, acc = {:2.4f} ; d= {:2.4f}".format(
                                t,
                                loss.item(),
                                (pred_label == y).sum() / batchsize,
                                torch.norm(delta.data),
                            )
                        )
                        # print('top-class={}; percent={}; '.format(top_class,count[top_class]/batchsize))

                del loss
            torch.cuda.empty_cache()
        # model.release_mem()
        del X_batch, inputs, yp, pred_label, model
        torch.cuda.empty_cache()

        return delta
    
    def attack_mult_iter_mini_batch_abstain(
            self, model, X, y, epsilon, lamda, num_iters, batchsize, sigma, mask=None
    ):
        """
        This function is used for the adversarial attack when the target objective
        is to achieve abstain (experimental).

        y: a target class if targeted attack (target = True)
        y: a ground-truth/original class if untargeted attack (target = False)
        """

        num_mini_batch = batchsize // self.mini_batch
        delta = torch.zeros_like(X, requires_grad=True)
        X_batch = X.repeat(batchsize, 1, 1, 1)
        y = y.repeat(self.mini_batch)

        # generate gaussian noisy images
        X_batch += torch.randn_like(X_batch).cuda() * sigma
        for t in range(num_iters):
            for j in range(num_mini_batch):
                inputs = X_batch[j : j + self.mini_batch] + delta.repeat(
                    self.mini_batch, 1, 1, 1
                )
                out = model(inputs)
                yp = F.softmax(out, dim=1)
                pred_label = torch.max(yp, 1)[1]

                # Get top-2 predictions
                top_probs, top_classes = torch.topk(yp, k=2, dim=1)
                p1, p2 = top_probs[:,0], top_probs[:,1]
                loss = -abs(p1 - p2).mean()

                # loss = torch.nn.CrossEntropyLoss()(out, y)
                loss.backward()

                # update noise/perturbation
                with torch.no_grad():
                    delta.data += (
                        lamda * delta.grad.detach() / torch.norm(delta.grad.detach())
                    )
                    delta.data = torch.min(
                        torch.max(delta.detach(), -X), 1 - X
                    )  # clip X+delta to [0,1]

                    # ====== masking step =====
                    if mask is not None:
                        # New masking step
                        delta.data *= (
                            epsilon
                            / torch.norm(delta.detach() * mask).clamp(min=epsilon) * mask
                        )
                    else:
                        delta.data *= epsilon / torch.norm(delta.detach()).clamp(
                            min=epsilon
                        )

                delta.grad.zero_()

                # display
                if t % 5 == 0 and t > 0:
                    with torch.no_grad():
                        count = torch.bincount(pred_label)
                        class_count = sorted(
                            torch.nonzero(count).reshape(1, -1), reverse=True
                        )
                        # top_class = torch.argmax(count)
                        topk = torch.topk(model(delta.detach() + X), 7)
                        print(
                            "\nt={:d}, loss={:2.4f}, acc = {:2.4f} ; d= {:2.4f}".format(
                                t,
                                loss.item(),
                                (pred_label == y).sum() / batchsize,
                                torch.norm(delta.data),
                            )
                        )
                        # print('top-class={}; percent={}; '.format(top_class,count[top_class]/batchsize))

                del loss
            torch.cuda.empty_cache()
        # model.release_mem()
        del X_batch, inputs, yp, pred_label, model
        torch.cuda.empty_cache()

        return delta
    
    def attack_mult_iter_mini_batch_uniform(
        self, model, X, y, target, epsilon, lamda, num_iters, batchsize, sigma, mask=None
    ):
        """
        y: a target class if targeted attack (target = True)
        y: a ground-truth/original class if untargeted attack (target = False)
        """

        num_mini_batch = batchsize // self.mini_batch
        delta = torch.zeros_like(X, requires_grad=True)
        X_batch = X.repeat(batchsize, 1, 1, 1)
        y = y.repeat(self.mini_batch)

        # generate gaussian noisy images
        X_batch += torch.randn_like(X_batch).cuda() * sigma
        for t in range(num_iters):
            for j in range(num_mini_batch):
                inputs = X_batch[j : j + self.mini_batch] + delta.repeat(
                    self.mini_batch, 1, 1, 1
                )
                out = model(inputs)
                yp = F.softmax(out, dim=1)
                pred_label = torch.max(yp, 1)[1]

                if target:
                    loss = -torch.nn.CrossEntropyLoss()(out, y)  # y => target label
                else:
                    loss = torch.nn.CrossEntropyLoss()(out, y)  # y => original label

                # loss = torch.nn.CrossEntropyLoss()(out, y)
                loss.backward()

                # update noise/perturbation
                with torch.no_grad():
                    delta.data += (
                        lamda * delta.grad.detach() / torch.norm(delta.grad.detach())
                    )
                    delta.data = torch.min(
                        torch.max(delta.detach(), -X), 1 - X
                    )  # clip X+delta to [0,1]

                    # ====== masking step =====
                    if mask is not None:
                        # keep only masked part
                        delta_masked = delta.detach() * mask

                        # number of active pixels in mask
                        num_mask_pixels = mask.sum()

                        if num_mask_pixels > 0:
                            # take sign of perturbation inside mask
                            delta_sign = torch.sign(delta_masked)

                            # scale uniformly across masked region
                            delta_uniform = delta_sign * mask * (
                                epsilon / torch.sqrt(num_mask_pixels.float())
                            )

                            delta.data = delta_uniform
                        else:
                            # no masked pixels, just zero out
                            delta.data.zero_()
                    else:
                        delta.data *= epsilon / torch.norm(delta.detach()).clamp(
                            min=epsilon
                        )

                delta.grad.zero_()

                # display
                if t % 5 == 0 and t > 0:
                    with torch.no_grad():
                        count = torch.bincount(pred_label)
                        class_count = sorted(
                            torch.nonzero(count).reshape(1, -1), reverse=True
                        )
                        # top_class = torch.argmax(count)
                        topk = torch.topk(model(delta.detach() + X), 7)
                        print(
                            "\nt={:d}, loss={:2.4f}, acc = {:2.4f} ; d= {:2.4f}".format(
                                t,
                                loss.item(),
                                (pred_label == y).sum() / batchsize,
                                torch.norm(delta.data),
                            )
                        )
                        # print('top-class={}; percent={}; '.format(top_class,count[top_class]/batchsize))

                del loss
            torch.cuda.empty_cache()
        # model.release_mem()
        del X_batch, inputs, yp, pred_label, model
        torch.cuda.empty_cache()

        return delta

    # =====================================================
    # method 3: No mini-batch - For ResNet only
    # =====================================================

    def attack_without_minibatch(
        self, model, X, y, target, epsilon, lamda, num_iters, batchsize, sigma, mask
    ):

        y = y.repeat(batchsize)

        delta = torch.zeros_like(X, requires_grad=True)
        X_batch = X.repeat(batchsize, 1, 1, 1)

        # generate gaussian noisy images
        X_batch += torch.randn_like(X_batch).cuda() * sigma

        for t in range(num_iters):
            inputs = X_batch + delta.repeat(batchsize, 1, 1, 1)

            out = model(inputs)
            yp = F.softmax(out, dim=1)
            pred_label = torch.max(yp, 1)[1]

            loss = torch.nn.CrossEntropyLoss()(out, y)  # .sum()
            loss.backward()

            # update noise/perturbation
            with torch.no_grad():
                delta.data += (
                    lamda * delta.grad.detach() / torch.norm(delta.grad.detach())
                )
                delta.data = torch.min(
                    torch.max(delta.detach(), -X), 1 - X
                )  # clip X+delta to [0,1]

                # ====== masking step =====
                if mask is not None:
                    delta.data *= (
                        epsilon / torch.norm(delta.detach()).clamp(min=epsilon) * mask
                    )
                else:
                    delta.data *= epsilon / torch.norm(delta.detach()).clamp(
                        min=epsilon
                    )

            delta.grad.zero_()

            # display
            if t % 10 == 0 and t > 0:
                with torch.no_grad():
                    count = torch.bincount(pred_label)
                    class_count = sorted(
                        torch.nonzero(count).reshape(1, -1), reverse=True
                    )
                    # top_class = torch.argmax(count)
                    topk = torch.topk(model(delta.detach() + X), 7)
                    print(
                        "\nt={:d}, loss={:2.4f}, acc = {:2.4f} ; d= {:2.4f}".format(
                            t,
                            loss.item(),
                            (pred_label == y).sum() / batchsize,
                            torch.norm(delta.data),
                        )
                    )
                    # print('top-class={}; percent={}; '.format(top_class,count[top_class]/batchsize))

            del loss

        final_delta = delta.detach().clone()
        del delta, X_batch, inputs, yp, pred_label, model
        torch.cuda.empty_cache()

        return final_delta
