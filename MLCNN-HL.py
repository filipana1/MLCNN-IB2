"""
Created on Fri May 13 16:52:25 2022

@author: panagiotis filippakis
"""

# Importing the required modules
from multiprocessing import Pool
import numpy as np
import pandas as pd
# from sklearn.metrics import hamming_loss
from time import time
import csv

start = time()  # metraei o xronos
# parametroi
number_of_attr = 120  # arithmos xaraktiristikon *************?????
number_of_classes = 101  # arithmos klaseon *************???
number_of_colums = 221  # arithmos stilon *************????


# getdata() function definition
def getdata(filename):
    with open(filename, 'r') as f:
        # reader = unicodecsv.reader(f,delimiter=',')
        reader = csv.reader(f, delimiter=',')
        return list(reader)


# delimiter=','

# Euclidean Distance
def eucledian(p1, p2):
    pa1 = np.array(p1)
    pb1 = np.asarray(pa1, dtype=float)
    # print('pb1',pb1)
    pa2 = np.array(p2)
    pb2 = np.asarray(pa2, dtype=float)
    # print('pb2',pb2)
    dist = np.linalg.norm(pb2 - pb1, axis=1)
    return np.argmin(dist)


# Function to calculate CNN
def predict(data_ar):
    flag1 = True  # metabliti termatismou while
    flag2 = False  # mpike sto 1o if
    flag3 = False  # mkike sto elif
    flag4 = False  # mkike sto else
    print('flag1', flag1)
    train_set = pd.DataFrame(data_ar)
    print('train_set\n', train_set)
    cs_set = pd.DataFrame()  # condensing set
    temp = pd.DataFrame()  # temporary set

    while flag1:
        for i in range(0, train_set.shape[0]):
            if (cs_set.shape[0] == 0):
                cs_set = cs_set.append(train_set.iloc[i])
                # cs_set = pd.concat([cs_set,train_set.iloc[i]],ignore_index = True)
                flag2 = True
                print(cs_set)

            elif (cs_set.shape[0] == 1):

                # A=cs_set.iloc[[0],[number_of_classes,number_of_colums-1]]
                # B=train_set.iloc[[i],[number_of_classes,number_of_colums-1]]
                A = np.array(cs_set.iloc[0, number_of_attr:number_of_colums])  # .reshape(1,number_of_classes)
                print(A)

                B = np.array(train_set.iloc[i, number_of_attr:number_of_colums])  # .reshape(1,number_of_classes)
                print(B)

                hl = np.sum(np.not_equal(A, B)) / float(A.size)
                print("A size", float(A.size))

                # hl=hamming_loss(np.array(A),np.array(B))
                # hamming_loss(np.array([[0, 1], [1, 1]]), np.zeros((2, 2))
                print('hl:', hl)

                if (hl > 0.043):  # parametros Hamming Loss**********????
                    cs_set = cs_set.append(train_set.iloc[i])
                    flag3 = True


                else:

                    # temp=temp.append(train_set.iloc[i],ignore_index=True)
                    temp = temp.append(train_set.iloc[i])
                    print('temp:', temp)


            else:
                point_dist = []  # lista apothikeuei tis apostaseis ton stoixeion
                A1 = train_set.iloc[i, 0:number_of_attr]
                print('Á1:', A1)
                B1 = cs_set.iloc[:, 0:number_of_attr]
                m_index = eucledian(B1, A1)
                # for j in range(0,cs_set.shape[0]):
                #     B1=cs_set.iloc[j,0:number_of_attr]
                #     print(B1)
                #     distances = eucledian(B1 ,A1)
                #     point_dist.append(distances) #krata tis apostaseis ton elements
                #     print('distances:', point_dist)
                # m=min(point_dist)#briskei tin mikroteri  apostasi tou point_dist
                # m_index = point_dist.index(m)#briskei ton endikti tis mikroteris apostasis sto arxeio cs_set
                print('index_of_minimum distance:', m_index)
                A2 = cs_set.iloc[m_index, number_of_attr:number_of_colums]
                print(A2)
                B2 = train_set.iloc[i, number_of_attr:number_of_colums]
                print(B2)
                hl1 = np.sum(np.not_equal(A2.to_numpy(), B2.to_numpy())) / float(A2.size)
                # hl1=hamming_loss(np.array(A2), np.array(B2))
                print('hl1:', hl1)
                # kritirio hl
                if (hl1 > 0.043):  # parametros Hamming Loss**********?????
                    cs_set = cs_set.append(train_set.iloc[i])
                    flag4 = True


                else:

                    # temp=temp.append(train_set.iloc[i],ignore_index=True)
                    temp = temp.append(train_set.iloc[i])
                    # print('temp:',temp)

        if (flag2 is True or flag3 is True or flag4 is True):
            flag1 = True
            flag2 = False
            flag3 = False
            flag4 = False
            train_set = temp
        else:
            flag1 = False

    length_cs_set = cs_set.shape[0]
    return [cs_set, length_cs_set]


# condensing_set=pd.DataFrame()#condensing set
# -------------------------------------------

reduct_rate = 0


def Cnn_Calculate(data_ar, index):
    reduction_rate_list = []
    final_cs_set = predict(data_ar)
    print(final_cs_set)
    final_cs_set[0].to_csv("/home/pit/Desktop/PycharmProjects/MCNN/mediamill_mcnn" + str(index) + ".csv", header=False,
                           index=False, encoding='utf-8')  # ????
    lenth_train_set = len(data_ar)
    print('lenth_train_set', lenth_train_set)
    reduction_rate = (1 - (final_cs_set[1] / lenth_train_set)) * 100
    total_results.insert(index, reduction_rate)
    return total_results


total_results = []  # lista me apotelesmata tou reduction rate
threads = []  # lista me threads

if __name__ == '__main__':
    # data_ar_1 = getdata('d_mediamill_norm_tr1.csv')  # *************???
    # data_ar_2 = getdata('d_mediamill_norm_tr2.csv')  # *************???
    # data_ar_3 = getdata('d_mediamill_norm_tr3.csv')  # *************???
    # data_ar_4 = getdata('d_mediamill_norm_tr4.csv')  # *************????
    # data_ar_5 = getdata('d_mediamill_norm_tr5.csv')  # *************???
    df1 = pd.read_csv('d_mediamill_norm_tr1.csv', header=None)  # *************get data from start
    df_1_1 = df1[:len(df1) // 5]  # *************
    df2 = pd.read_csv('d_mediamill_norm_tr2.csv', header=None)  # *************get data from start
    df_1_2 = df2[:len(df2) // 5]  # *************
    df3 = pd.read_csv('d_mediamill_norm_tr3.csv', header=None)  # *************get data from start
    df_1_3 = df3[:len(df3) // 5]  # *************
    df4 = pd.read_csv('d_mediamill_norm_tr4.csv', header=None)  # *************get data from start
    df_1_4 = df4[:len(df4) // 5]  # *************
    df5 = pd.read_csv('d_mediamill_norm_tr5.csv', header=None)  # *************get data from start
    df_1_5 = df5[:len(df5) // 5]  # *************
    pool = Pool(processes=6)
    reduction_rate_list = pool.starmap(Cnn_Calculate, [(df_1_1, 1),
                                                       (df_1_2, 2),
                                                       (df_1_3, 3),
                                                       (df_1_4, 4),
                                                       (df_1_5, 5)])
    pool.close()
    pool.join()

    reduction_rate_sum = 0

    reduction_rate_list = [reduction_rate for reduction_rate_l in reduction_rate_list for reduction_rate in
                           reduction_rate_l]
    print('reduction_rate_list:', reduction_rate_list)
    for r in reduction_rate_list:  # athroisma ton hamming loss
        reduction_rate_sum += r

    average_reduction_rate = reduction_rate_sum / 5  # mesos oros ton hamming loss
    print('average_reduction_rate', str(round(average_reduction_rate, 2)) + "%")
    print(f'Time taken to run: {time() / 60 - start / 60} minutes')
