#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <algorithm>
#include <random>

using namespace std;

// Tính khoảng cách Euclidean giữa 2 điểm
float distanceEuclid(const vector<float> &a, const vector<float> &b)
{
    float sum = 0;
    for (size_t i = 0; i < a.size(); i++)
    {
        float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sqrt(sum);
}

// Tìm k nearest neighbors
vector<int> kNearestNeighbors(const vector<vector<float>> &samples, int index, int k)
{
    vector<pair<float, int>> dist;

    for (int i = 0; i < samples.size(); i++)
    {
        if (i == index)
            continue;
        float d = distanceEuclid(samples[index], samples[i]);
        dist.push_back({d, i});
    }

    sort(dist.begin(), dist.end());

    vector<int> neighbors;
    for (int i = 0; i < k; i++)
    {
        neighbors.push_back(dist[i].second);
    }
    return neighbors;
}

// Hàm Populate trong mã giả
void Populate(int N, int i, const vector<int> &nnarray, const vector<vector<float>> &Sample, vector<vector<float>> &Synthetic, int &newindex)
{
    int k = nnarray.size();
    int numattrs = Sample[0].size();

    while (N != 0)
    {
        int nn = rand() % k; // chọn 1 trong k hàng xóm

        vector<float> newsample(numattrs);

        for (int attr = 0; attr < numattrs; attr++)
        {
            float dif = Sample[nnarray[nn]][attr] - Sample[i][attr];
            float gap = static_cast<float>(rand()) / RAND_MAX; // [0,1]
            newsample[attr] = Sample[i][attr] + gap * dif;
        }

        Synthetic[newindex++] = newsample;
        N--;
    }
}

int main()
{
    srand(time(NULL));

    // ============= VÍ DỤ ===================
    // Dữ liệu thiểu số (3 mẫu, mỗi mẫu 2 thuộc tính)
    vector<vector<float>> Sample = {
        {1.0, 1.0},
        {2.0, 1.5},
        {1.5, 1.2}};

    int T = Sample.size();
    int N_percent = 200; // tạo thêm 200% dữ liệu
    int k = 2;           // nearest neighbors

    // ----------- Theo mã giả ----------
    if (N_percent < 100)
    {
        shuffle(Sample.begin(), Sample.end(), std::mt19937(std::random_device{}()));
        T = (N_percent / 100.0) * T;
        N_percent = 100;
    }

    int N = N_percent / 100; // số synthetic cho mỗi mẫu
    int num_new = N * T;     // tổng synthetic
    int numattrs = Sample[0].size();

    vector<vector<float>> Synthetic(num_new, vector<float>(numattrs));
    int newindex = 0;

    // ----------- Bắt đầu SMOTE ----------
    for (int i = 0; i < T; i++)
    {
        vector<int> nnarray = kNearestNeighbors(Sample, i, k);
        Populate(N, i, nnarray, Sample, Synthetic, newindex);
    }

    // ----------- In kết quả -------------
    cout << "Synthetic samples generated:\n";
    for (auto &s : Synthetic)
    {
        for (float v : s)
            cout << v << " ";
        cout << endl;
    }

    return 0;
}
