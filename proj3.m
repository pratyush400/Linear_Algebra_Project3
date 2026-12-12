[X,A,mu]= data_matrix("unpadded");
[test_imgs, subjects] = readImgset1("unpadded", 14:15);

[U, S, V] = svd(A, 'econ');
plot(diag(S));

r = size(S,1);
error_percent = zeros(r,1);
for k = 1:r
    X_k = U(:,1:k) * S(1:k,1:k) * V(:,1:k)' + mu;
    error_percent(k) = norm(X - X_k, 'fro')^2 / norm(X, 'fro')^2;

end
targets = [0.30 0.20 0.10 0.05];
for t = targets
    k_needed = find(error_percent <= t, 1);
    fprintf('Components needed for %d%% error: %d\n', round(t*100), k_needed);
end
k = find(error_percent <= 0.10, 1); 
m = size(X,1); %features
n = size(X,2); %number of imgs
og = m*n;
compress = m+ k*m + k*n;
factor = og/compress;
fprintf("The factor by which we can reduce the image: %.4f\n", factor);
s = diag(S);
capture = s(1)^2 / sum(s.^2);
fprintf('PC1 captures %.4f\n', capture);

capture2 = s(2)^2 / sum(s.^2);
capture3 = s(3)^2 / sum(s.^2);
fprintf('PC1 = %.4f + PC2 = %.4f + PC3 = %.4f combined  = %.4f\n', capture,capture2,capture3,capture+capture2+capture3);

d = [20, 50, 70, 100];
img = reshape(X(:,1), 116, 98);

figure;
subplot(1, numel(d)+1, 1);
imshow(img, []);
title('Original');

for i = 1:numel(d)
    t = d(i);
    score = U(:,1:t)' * A;
    approx = U(:,1:t) * score + mu;
    subplot(1, numel(d)+1, i+1);
    imshow(reshape(approx(:,1), 116, 98), []);
    title(sprintf('d = %d, err = %.3f', t,percentage_error(X,approx)));
    fprintf('For d = %d, the error is %.4f%% \n',t,percentage_error(X,approx)*100);
end

A_test = test_imgs - mu;                    
score_test = U(:,1:50)' * A_test;         
approx_test = U(:,1:50) * score_test + mu;  
err_test = percentage_error(test_imgs, approx_test);
fprintf('Test approximation error: %.4f\n', err_test);

figure;
cols = [1, size(test_imgs,2)];   %1img pertest subject
for i = 1:numel(cols)
    c = cols(i);
    subplot(2, numel(cols), i);
    imshow(reshape(test_imgs(:,c), 116, 98), []);
    title(sprintf('Test original %d', c));
    subplot(2, numel(cols), i + numel(cols));
    imshow(reshape(approx_test(:,c), 116, 98), []);
    title(sprintf('Reconstruction %d (d = 50)', c));
end

rotated_img = imread("subject15rotated.jpeg");
rotated_img = double(rotated_img(:));
A_rot =  rotated_img - mu;
score_rot = U(:,1:50)' * A_rot;
approx_rot = U(:,1:50) * score_rot + mu;
err_rot = percentage_error(rotated_img,approx_rot);
rel_err_cetered_A_test = norm(A_test - U(:,1:50)*score_test,'fro')^2 / norm(A_test,'fro')^2;
figure;
subplot(1,2,1);
imshow(reshape(rotated_img, 116, 98), []);
title('Rotated original');

subplot(1,2,2);
imshow(reshape(approx_rot, 116, 98), []);
title('Reconstruction of rotated (d = 50)');
fprintf('Rotated image approximation error: %.4f\n', err_rot);



figure;
imagesc(reshape(mu, 116, 98));
colormap gray;
axis image off;
title('Mean face');

figure;
subplot(1,4,1);
imshow(reshape(U(:,1), 116, 98), []);
title('Eigenface1');

subplot(1,4,2);
imshow(reshape(U(:,2), 116, 98), []);
title('Eigenface2');

subplot(1,4,3);
imshow(reshape(U(:,3), 116, 98), []);
title('Eigenface3');

subplot(1,4,4);
imshow(reshape(U(:,4), 116, 98), []);
title('Eigenface4');



function [X, A, mu] = data_matrix(imgfolder)
X = [];
A = [];
mu = [];
col = 1;
for num = 1:13
    file = dir(fullfile(imgfolder, sprintf('subject%02d.*.pgm', num)));

    for k =1:numel(file)
        Xi = double(imread(fullfile(file(k).folder, file(k).name))); 
        X(:,col) = Xi(:);
        col = col + 1;
    end
end
mu = mean(X,2);
A = X - mu;
end


function [imgs, subjects] = readImgset1(imgfolder, nums)

files = [];
for num = nums
    files = [files; dir(fullfile(imgfolder, sprintf('subject%02d.*.pgm', num)))]; %#ok<AGROW>
end
img1 = imread(fullfile(files(1).folder, files(1).name));
M = numel(img1);
subjects = numel(files);
imgs = zeros(M, numel(files));
for k =1:numel(files)
    img = imread(fullfile(files(k).folder, files(k).name));
    imgs(:,k) = img(:);
end
disp(size(imgs));
end

function [error] = percentage_error(test_imgs, approx_test)
error = norm(test_imgs - approx_test, 'fro')^2 / norm(test_imgs, 'fro')^2;
end





