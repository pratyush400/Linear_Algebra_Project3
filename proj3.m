

[X,A,mu]= data_matrix("unpadded");


[U, V, Sigma] = svd(A);
plot(Sigma);


end
function [X, A, mu] = data_matrix(imgfolder)
X = [];
A = [];
mu = [];
col = 1;
for num = 1:13
    file = dir(fullfile(imgfolder, sprintf('subject%02d.*.pgm', num)));

    for k =1:numel(file)
        Xi = imread(fullfile(file(k).folder, file(k).name)); 
        X(:,col) = Xi(:);
        col = col + 1;
    end
end
mu = mean(X,2);
A = X - mu;
end


function [imgs, subjects] = readImgset1(imgfolder)

files = dir(fullfile(imgfolder, 'subject*.pgm'));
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





