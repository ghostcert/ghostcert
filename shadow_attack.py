import torch


def get_acc(output: torch.Tensor, y: torch.Tensor) -> (float, int):
    pred = output.argmax(1)
    correct = len(pred[pred == y])
    return 100. * float(correct) / float(len(pred)), correct


def get_tv(t: torch.Tensor) -> torch.Tensor:
    x_wise = t[:, :, 1:] - t[:, :, :-1]
    y_wise = t[:, 1:, :] - t[:, :-1, :]
    return (x_wise * x_wise).sum() + (y_wise * y_wise).sum()


def get_sim(t: torch.Tensor) -> torch.Tensor:
    return ((t[0] - t[1]) ** 2 + (t[1] - t[2]) ** 2 + (t[0] - t[2]) ** 2).norm(p=2)


def get_color(t: torch.Tensor) -> torch.Tensor:
    return t.abs().mean([1, 2]).norm() ** 2

class SmoothAttack:
    def __init__(self, classifier: torch.nn.Module, mini_batch: int = 3):
        self.classifier = classifier
        self.mini_batch = mini_batch
        self._loss = torch.nn.CrossEntropyLoss(reduction='mean').cuda()

    # =====================================================
    # method 1: original code
    # =====================================================

    def perturb(self, x: torch.Tensor, y: int, target: True, sigma: float = 0.5, batch: int = 400, steps: int = 300,
                # duplicate_rgb: bool = False, 
                lr: float = 0.1, tv_lam: float = 0.1, ch_lam: float = 20.0,
                dissim_lam: float = 10.0, eps_limit: int = None, **_) -> torch.Tensor:
        '''
        y: a target class if targeted attack (target = True)
        y: a ground-truth/original class if untargeted attack (target = False)
        '''
        
        print('Ignored args are: ', _)
        torch.manual_seed(6247423)

        # t = torch.rand_like(x[0] if duplicate_rgb else x).cuda() - 0.5
        # t = torch.rand_like(x[0]).cuda() - 0.5 # one channel
        t = torch.rand_like(x).cuda() - 0.5 # RGB channel
        
        t.requires_grad_()

        copy_size = (batch, 1, 1, 1)
        x_batch = x.repeat(copy_size).cuda()
        x_batch = x_batch + torch.randn_like(x_batch).cuda() * sigma
        y = torch.LongTensor([y]).cuda().repeat((batch,))

        # if print_stats:
        #     j_header('step', 'acc', 'loss', 'cls', 'tv', 'col', 'dissim')
        for i in range(steps):
            
            # ct = t.repeat((3, 1, 1)) if duplicate_rgb else t
            # ct = t.repeat((3, 1, 1)) # one channel
            ct = t # RGB channel
            
            cur_in = x_batch + ct.repeat(copy_size)
            outputs = self.classifier(cur_in)
            acc, correct = get_acc(outputs, y)
            
            # ===============================================
            
            # 1. for changing prediction
            if target:
                cl_loss = -torch.mean(self._loss(outputs, y))
            else:
                cl_loss = torch.mean(self._loss(outputs, y))
            
            # 2. smoothing
            tv_loss = get_tv(ct)        
            
            # 3. minimize perturbation globally
            col_loss = get_color(ct)   
            
            # 4. minimize the change among/between channels
            # dissim_loss = 0 if duplicate_rgb else get_sim(ct)
            # dissim_loss = 0 # one channel
            dissim_loss = get_sim(ct) # RGB channel 
            # ===============================================
            
            loss = cl_loss - tv_lam * tv_loss - ch_lam * col_loss - dissim_lam * dissim_loss
            loss.backward()

            # Check if restricting l2 norm of perturbation
            if eps_limit:
                t.data += (lr * t.grad.data.detach())
                t.data = torch.min(torch.max(t.detach(), -x), 1 - x) # clip X+delta to [0,1]

                curr_norm = torch.norm(t.detach())
                if curr_norm < eps_limit:
                    # If the actual norm is less than limit, upscale
                    t.data *= eps_limit / curr_norm
                else:
                    # If actual norm is greater than limit, downscale
                    t.data *= eps_limit / curr_norm.clamp(min=eps_limit)
            else:
                t.data = t.data + lr * t.grad.data
            t.grad.data.zero_()

            # if print_stats:
            #     j_print(i, acc, loss, cl_loss, tv_loss, col_loss, dissim_loss)
            if i%100==0 and i>0:
                print(i, acc, loss.item(), cl_loss.item(), tv_loss.item(), col_loss.item(), dissim_loss.item())

        # ct = t.repeat((3, 1, 1)) if duplicate_rgb else t
        #ct = t.repeat((3, 1, 1))# one channel
        # ct = t # RGB channel

        # original code return
        # return torch.clamp((x + ct).data, 0.0, 1.0)

        # return perturbation only to match with our attack method
        return t.data
    
    def perturb_abstain(self, x: torch.Tensor, y: int, target: True, sigma: float = 0.5, batch: int = 400, steps: int = 300,
                        lr: float = 0.1, tv_lam: float = 0.1, ch_lam: float = 20.0,
                        dissim_lam: float = 10.0, eps_limit: int = None, **_) -> torch.Tensor:
        """
        This function is used for the adversarial attack when the target objective
        is to achieve abstain (experimental).

        y: a target class if targeted attack (target = True)
        y: a ground-truth/original class if untargeted attack (target = False)
        """
        
        print('Ignored args are: ', _)
        torch.manual_seed(6247423)

        # t = torch.rand_like(x[0] if duplicate_rgb else x).cuda() - 0.5
        # t = torch.rand_like(x[0]).cuda() - 0.5 # one channel
        t = torch.rand_like(x).cuda() - 0.5 # RGB channel
        
        t.requires_grad_()

        copy_size = (batch, 1, 1, 1)
        x_batch = x.repeat(copy_size).cuda()
        x_batch = x_batch + torch.randn_like(x_batch).cuda() * sigma
        y = torch.LongTensor([y]).cuda().repeat((batch,))

        # if print_stats:
        #     j_header('step', 'acc', 'loss', 'cls', 'tv', 'col', 'dissim')
        for i in range(steps):
            
            # ct = t.repeat((3, 1, 1)) if duplicate_rgb else t
            # ct = t.repeat((3, 1, 1)) # one channel
            ct = t # RGB channel
            
            cur_in = x_batch + ct.repeat(copy_size)
            outputs = self.classifier(cur_in)
            yp = torch.nn.functional.softmax(outputs, dim=1)
            acc, correct = get_acc(outputs, y)
            
            # ===============================================
            
            # 1. for changing prediction
            if target:
                # Get top-2 predictions
                top_probs, top_classes = torch.topk(yp, k=2, dim=1)
                p1, p2 = top_probs[:,0], top_probs[:,1]
                cl_loss = -abs(p1 - p2).mean()
            else:
                cl_loss = torch.mean(self._loss(outputs, y))
            
            # 2. smoothing
            tv_loss = get_tv(ct)        
            
            # 3. minimize perturbation globally
            col_loss = get_color(ct)   
            
            # 4. minimize the change among/between channels
            # dissim_loss = 0 if duplicate_rgb else get_sim(ct)
            # dissim_loss = 0 # one channel
            dissim_loss = get_sim(ct) # RGB channel 
            # ===============================================
            
            loss = cl_loss - tv_lam * tv_loss - ch_lam * col_loss - dissim_lam * dissim_loss
            loss.backward()

            # Check if restricting l2 norm of perturbation
            if eps_limit:
                t.data += (lr * t.grad.data.detach())
                t.data = torch.min(torch.max(t.detach(), -x), 1 - x) # clip X+delta to [0,1]

                curr_norm = torch.norm(t.detach())
                if curr_norm < eps_limit:
                    # If the actual norm is less than limit, upscale
                    t.data *= eps_limit / curr_norm
                else:
                    # If actual norm is greater than limit, downscale
                    t.data *= eps_limit / curr_norm.clamp(min=eps_limit)
            else:
                t.data = t.data + lr * t.grad.data
            t.grad.data.zero_()

            # if print_stats:
            #     j_print(i, acc, loss, cl_loss, tv_loss, col_loss, dissim_loss)
            if i%100==0 and i>0:
                print(i, acc, loss.item(), cl_loss.item(), tv_loss.item(), col_loss.item(), dissim_loss.item())

        # ct = t.repeat((3, 1, 1)) if duplicate_rgb else t
        #ct = t.repeat((3, 1, 1))# one channel
        # ct = t # RGB channel

        # original code return
        # return torch.clamp((x + ct).data, 0.0, 1.0)

        # return perturbation only to match with our attack method
        return t.data
    
    # =====================================================
    # method 2: modified code for attacking densepure (diffusion denoiser + transformer-based classifier)
    # =====================================================

    def perturb_densepure(self, x: torch.Tensor, y: int, target: True, sigma: float = 0.5, batch: int = 400, steps: int = 300,
                # duplicate_rgb: bool = False, 
                lr: float = 0.1, tv_lam: float = 0.1, ch_lam: float = 20.0,
                dissim_lam: float = 10.0, eps_limit: int = None, **_) -> torch.Tensor:
        '''
        y: a target class if targeted attack (target = True)
        y: a ground-truth/original class if untargeted attack (target = False)
        '''
        
        print('Ignored args are: ', _)
        torch.manual_seed(6247423)

        # t = torch.rand_like(x[0] if duplicate_rgb else x).cuda() - 0.5
        # t = torch.rand_like(x[0]).cuda() - 0.5 # one channel
        t = torch.rand_like(x).cuda() - 0.5 # RGB channel
        
        t.requires_grad_()

        x_batch = x.repeat(batch, 1, 1, 1).cuda()
        x_batch = x_batch + torch.randn_like(x_batch).cuda() * sigma
        y = torch.LongTensor([y]).cuda().repeat((self.mini_batch,))

        # if print_stats:
        #     j_header('step', 'acc', 'loss', 'cls', 'tv', 'col', 'dissim')
        
        num_mini_batch = batch // self.mini_batch                
                
        for i in range(steps):
            for j in range(num_mini_batch):
                # ct = t.repeat((3, 1, 1)) if duplicate_rgb else t
                # ct = t.repeat((3, 1, 1)) # one channel
                ct = t # RGB channel
                
                cur_in = x_batch[j:j+self.mini_batch] + ct.repeat(self.mini_batch, 1, 1, 1)
                outputs = self.classifier(cur_in)
                acc, correct = get_acc(outputs, y)
                
                # ===============================================
                
                # 1. for changing prediction
                if target:
                    cl_loss = -torch.mean(self._loss(outputs, y))
                else:
                    cl_loss = torch.mean(self._loss(outputs, y))
                
                # 2. smoothing
                tv_loss = get_tv(ct)        
                
                # 3. minimize perturbation globally
                col_loss = get_color(ct)   
                
                # 4. minimize the change among/between channels
                # dissim_loss = 0 if duplicate_rgb else get_sim(ct)
                # dissim_loss = 0 # one channel
                dissim_loss = get_sim(ct) # RGB channel 
                # ===============================================
                
                loss = cl_loss - tv_lam * tv_loss - ch_lam * col_loss - dissim_lam * dissim_loss
                loss.backward()

                # Check if restricting l2 norm of perturbation
                if eps_limit:
                    t.data += (lr * t.grad.data.detach())
                    t.data = torch.min(torch.max(t.detach(), -x), 1 - x) # clip X+delta to [0,1]

                    curr_norm = torch.norm(t.detach())
                    if curr_norm < eps_limit:
                        # If the actual norm is less than limit, upscale
                        t.data *= eps_limit / curr_norm
                    else:
                        # If actual norm is greater than limit, downscale
                        t.data *= eps_limit / curr_norm.clamp(min=eps_limit)
                else:
                    t.data = t.data + lr * t.grad.data
                t.grad.data.zero_()

                # if print_stats:
                #     j_print(i, acc, loss, cl_loss, tv_loss, col_loss, dissim_loss)
                if i%5==0 and i>0:
                    print('\nt={:d}, acc = {:2.4f}, cl_loss={:2.4f}, tv_loss={:2.4f}, col_loss={:2.4f}, dissim_loss={:2.4f};'.
                          format(i, acc, cl_loss.item(), tv_loss.item(), col_loss.item(), dissim_loss.item()))
        # ct = t.repeat((3, 1, 1)) if duplicate_rgb else t
        #ct = t.repeat((3, 1, 1))# one channel
        # ct = t # RGB channel

        # original code return
        # return torch.clamp((x + ct).data, 0.0, 1.0)

        # return perturbation only to match with our attack method
        return t.data
    
    def perturb_densepure_abstain(self, x: torch.Tensor, y: int, target: True, sigma: float = 0.5, batch: int = 400, steps: int = 300,
                # duplicate_rgb: bool = False, 
                lr: float = 0.1, tv_lam: float = 0.1, ch_lam: float = 20.0,
                dissim_lam: float = 10.0, eps_limit: int = None, **_) -> torch.Tensor:
        """
        This function is used for the adversarial attack when the target objective
        is to achieve abstain (experimental).

        y: a target class if targeted attack (target = True)
        y: a ground-truth/original class if untargeted attack (target = False)
        """
        
        print('Ignored args are: ', _)
        torch.manual_seed(6247423)

        # t = torch.rand_like(x[0] if duplicate_rgb else x).cuda() - 0.5
        # t = torch.rand_like(x[0]).cuda() - 0.5 # one channel
        t = torch.rand_like(x).cuda() - 0.5 # RGB channel
        
        t.requires_grad_()

        x_batch = x.repeat(batch, 1, 1, 1).cuda()
        x_batch = x_batch + torch.randn_like(x_batch).cuda() * sigma
        y = torch.LongTensor([y]).cuda().repeat((self.mini_batch,))

        # if print_stats:
        #     j_header('step', 'acc', 'loss', 'cls', 'tv', 'col', 'dissim')
        
        num_mini_batch = batch // self.mini_batch                
                
        for i in range(steps):
            for j in range(num_mini_batch):
                # ct = t.repeat((3, 1, 1)) if duplicate_rgb else t
                # ct = t.repeat((3, 1, 1)) # one channel
                ct = t # RGB channel
                
                cur_in = x_batch[j:j+self.mini_batch] + ct.repeat(self.mini_batch, 1, 1, 1)
                outputs = self.classifier(cur_in)
                yp = torch.nn.functional.softmax(outputs, dim=1)
                acc, correct = get_acc(outputs, y)
                
                # ===============================================
                
                # 1. for changing prediction
                if target:
                    # Get top-2 predictions
                    top_probs, top_classes = torch.topk(yp, k=2, dim=1)
                    p1, p2 = top_probs[:,0], top_probs[:,1]
                    cl_loss = -abs(p1 - p2).mean()
                else:
                    cl_loss = torch.mean(self._loss(outputs, y))
                
                # 2. smoothing
                tv_loss = get_tv(ct)        
                
                # 3. minimize perturbation globally
                col_loss = get_color(ct)   
                
                # 4. minimize the change among/between channels
                # dissim_loss = 0 if duplicate_rgb else get_sim(ct)
                # dissim_loss = 0 # one channel
                dissim_loss = get_sim(ct) # RGB channel 
                # ===============================================
                
                loss = cl_loss - tv_lam * tv_loss - ch_lam * col_loss - dissim_lam * dissim_loss
                loss.backward()

                # Check if restricting l2 norm of perturbation
                if eps_limit:
                    t.data += (lr * t.grad.data.detach())
                    t.data = torch.min(torch.max(t.detach(), -x), 1 - x) # clip X+delta to [0,1]

                    curr_norm = torch.norm(t.detach())
                    if curr_norm < eps_limit:
                        # If the actual norm is less than limit, upscale
                        t.data *= eps_limit / curr_norm
                    else:
                        # If actual norm is greater than limit, downscale
                        t.data *= eps_limit / curr_norm.clamp(min=eps_limit)
                else:
                    t.data = t.data + lr * t.grad.data
                t.grad.data.zero_()

                # if print_stats:
                #     j_print(i, acc, loss, cl_loss, tv_loss, col_loss, dissim_loss)
                if i%5==0 and i>0:
                    print('\nt={:d}, acc = {:2.4f}, cl_loss={:2.4f}, tv_loss={:2.4f}, col_loss={:2.4f}, dissim_loss={:2.4f};'.
                          format(i, acc, cl_loss.item(), tv_loss.item(), col_loss.item(), dissim_loss.item()))
        # ct = t.repeat((3, 1, 1)) if duplicate_rgb else t
        #ct = t.repeat((3, 1, 1))# one channel
        # ct = t # RGB channel

        # original code return
        # return torch.clamp((x + ct).data, 0.0, 1.0)

        # return perturbation only to match with our attack method
        return t.data